# 在 K3 上运行成像或识别

| 任务 | 输入 | 输出 | 权重 |
| --- | --- | --- | --- |
| 独立成像 | 一次 NX 录制的已完成 ADC 帧和 `imaging_input.json` | 原尺寸 Gray8 或原色 RGB | 不需要 |
| 独立识别 | 已有 RGB 图片、已知色表的 Gray8，或 H.264 录像 | 原图坐标框 | 需要本地检测模型 |
| 联合回放 | 同一份 ADC 会话 | 原图坐标框，可选预览 | 需要本地检测模型 |

若要读懂算法，先看[硬件图册的图 3、4、5](K3_HARDWARE_DATAFLOW.md)：距离 FFT 沿一次扫频的采样轴；慢时间 FFT 沿同一距离频点的扫频轴。之后先插值复数再算功率，最后才按原色表生成模型需要的颜色。只出框时不必保存整幅伪彩图。

## 板端准备

这些命令在已准备好工具链和依赖的 **RISC-V K3** 上执行，不操作雷达驱动。需要 GCC/C++17、OpenMP、FFTW 双精度、OpenCV 开发头文件、NumPy 和 Pillow；推理另需与现有部署匹配的 SpaceMIT ONNX Runtime 和原项目的 Python 模块。H.264 解码使用本地 FFmpeg 和 ffprobe。已有板端部署沿用 `/root/radarbrain_k3_20261108`；模型与录制不在仓库里。

在源码仓库根目录开始，`NX` 设为你的**会话目录**，不是单个 bin。该目录中应有 `imaging_input.json`，其 `raw_directory` 指向包含已完成 `segment_*.bin` 的子目录。历史示例是单发射、128 个 chirp、每个 1024 点、4I+4Q 小端 int16，每帧 2 MiB。更换 chirp 数、帧内间隔或波形时沿用同一入口；保留录制的 `radar_config_snapshot.cfg` 和完整仓库中的采集配置解析器。支持范围、如何选择历史和物理坐标，见[不同 chirp 的回放说明](K3_CHIRP_PROFILES.md)。

```sh
LAB="$(pwd)/src/k3/perf_lab"
export K3_ROOT=/root/radarbrain_k3_20261108
. "$LAB/env.sh"
export PYTHONPATH="$LAB:$LAB/../optimization_v2/app:$K3_ROOT/optimization_v2/app:$PYTHONPATH"
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=4
LIB=$(mktemp -d)
OUT=$(mktemp -d)
NX=/path/to/completed/session
sh "$LAB/build_replay.sh" "$LIB"
```

这个构建脚本只编译默认回放需要的五个库，输出到 `LIB`。各命令的输出使用新目录。下面的 1 m/s 是历史回放采用的预览速度，不是实测轨迹；3 cm 是渲染网格间距，不是实测空间分辨率。

## 只成像

```sh
python3 "$LAB/image_adc.py" --data "$NX" --libs "$LIB" --velocity-mps 1 \
  --format gray --output "$OUT/gray"
```

历史配置输出 2668×1334 的全幅灰度 PNG。用 `--format rgb` 生成原色 RGB。`--geometry contract --fft-layout auto` 按录制波形生成坐标，并对当前尺寸试两种 FFT 内存布局；两项选择均写入 `imaging.json`。测量图像计算吞吐时用 `--benchmark-frames 200 --no-png` 和新的输出目录；包含热文件读取与整图生成，不计磁盘 PNG 编码。完整图片或视频已经准备好时可以跳过这一步，直接识别。

## 只识别

矩形快档输入的高为 640、宽为 384。若已有该本地模型，直接设置 `MODEL`；若只有项目指定的原方形权重，可用 [make_rect_yolo.py](../src/k3/perf_lab/make_rect_yolo.py) 在本地产生一份。脚本会检查原图模型指纹；改变画布会改变网络上下文，方形与矩形的检测结果不保证逐位一致。

```sh
MODEL="$OUT/rect384.onnx"
python3 "$LAB/make_rect_yolo.py" "$K3_ROOT/optimization_v4/models/yolo11_int8_percentile.onnx" "$MODEL" --width 384
# 读取上一步保存的灰度图，按原色表还原网络输入。
python3 "$LAB/replay_k3.py" --root "$K3_ROOT" --libs "$LIB" --images "$OUT/gray" \
  --encoding nx-jet15000-white0 --fast-model "$MODEL" --output "$OUT/image_boxes"
```

已有 RGB 图片时将 `--images` 指到图片目录并使用 `--encoding rgb`。已有 H.264 录像时使用独立视频入口：

```sh
python3 "$LAB/replay_video.py" --root "$K3_ROOT" --libs "$LIB" --model "$MODEL" \
  --video /path/to/recording.mp4 --decoder software --workers 1 --prep full \
  --slots 4 --output "$OUT/video.json"
```

## 联合回放与核对

```sh
sh "$LAB/replay_adc_3cm.sh" --root "$K3_ROOT" --libs "$LIB" --nx-session "$NX" --velocity-mps 1 \
  --fast-model "$MODEL" --display-every 0 --output "$OUT/adc_boxes"
```

在 `frames.jsonl` 检查每个源文件及其原图框，在 `run.json` 检查路由和完成帧数。若要看图，把 `--display-every 0` 改成 `--display-every 1 --preview-format indexed`，输出目录换新；这会额外编码文件。联合入口省略 `--fast-model` 时使用本地原方形模型。

连续性和延迟由 [bench_product_nx.py](../src/k3/perf_lab/bench_product_nx.py) 测量；历史复测配置需要两个已完成的物理帧，它会用整幅参考结果核对模型张量、原始输出和框：

```sh
python3 "$LAB/bench_product_nx.py" --root "$K3_ROOT" --data "$NX" --libs "$LIB" --model "$MODEL" \
  --engine energy32 --footprint rvv --az-tile 16 --slots 3 --spacing .03 \
  --rate 30 --seconds 120 --output "$OUT/paced.json"
```

图 2 中的毫秒数有更窄的计时边界。要单独复测同一帧的双精度前端，在已有 `libnx_front.so` 的环境用 [bench_fft_paths.py](../src/k3/perf_lab/fft_lesson/bench_fft_paths.py)；要定位差距，用 [bench_fftw_stages.py](../src/k3/perf_lab/fft_lesson/bench_fftw_stages.py) 拆分：

```sh
python3 "$LAB/fft_lesson/bench_fftw_stages.py" /path/to/segment_0.bin \
  --lab "$LAB" --library "$LIB/libnx_front.so" --label K3-X100
```

[三平台边界、实测值和分段结果](K3_HARDWARE_DATAFLOW.md#fft-frontend)。一小时回放验证的是处理持续性；两个历史帧没有过阈值目标，不能用空框估计识别准确率。
