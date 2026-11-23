# K3 板端成像与检测

| 输入 → 输出 | 入口 | 需要 YOLO 权重 |
| --- | --- | --- |
| 完整 ADC 帧 → 扇形 Gray8 / RGB | [image_adc.py](perf_lab/image_adc.py) | 否 |
| 已有图片 → 原图坐标框 | [replay_k3.py](perf_lab/replay_k3.py)；原版入口 [run_int8.sh](optimization_v5/run_int8.sh) | 是 |
| H.264 文件 → 逐帧检测结果 | [replay_video.py](perf_lab/replay_video.py) | 是 |
| 完整 ADC 帧 → 逐帧检测结果，可选显示图 | [replay_adc_3cm.sh](perf_lab/replay_adc_3cm.sh) | 是 |

准备环境、编译和复跑见 [板端命令](../../docs/K3_REPLAY.md)。[硬件图册](../../docs/K3_HARDWARE_DATAFLOW.md)说明 X100 通用核、RVV 和进迭 A100 AI 核分别承担哪些计算。

原部署以 `/root/radarbrain_k3_20261108` 为根目录。v5 负责原生图片读取、前处理与 NMS，依赖 v4 厂商 INT8 模型、v3 前处理和根目录 `app/`；v2 的 RDA、BP 和 RD 仍是独立入口。新板准备依赖时核对 [运行库清单](RUNTIME_PACKAGES.json) 和 [运行说明](../../docs/RUNNING.md)。权重和校准输入只在本地；[量化说明](optimization_v4/量化复现/README.md)不包含模型文件。
