# K3 回放与原生计算

[板端准备、构建和命令](../../../docs/K3_REPLAY.md) · [CPU / GPU / K3 硬件图册与实测](../../../docs/K3_HARDWARE_DATAFLOW.md)

| 入口 | 职责 |
| --- | --- |
| [build_replay.sh](build_replay.sh) | 用现有板端头文件和库，编译默认回放所需的五个原生库 |
| [image_adc.py](image_adc.py) | 只读完整物理帧，生成原尺寸 Gray8 或原色 RGB，不启动检测会话 |
| [replay_adc_3cm.sh](replay_adc_3cm.sh) | 3 cm 网格、16 列 FFT、窄功率缓冲、RVV 邻点着色、三槽流水 |
| [replay_k3.py](replay_k3.py) / [replay_video.py](replay_video.py) | 已有图像、完成帧或录像到原图坐标框 |
| [bench_product_nx.py](bench_product_nx.py) | 按外部时钟投递，核对模型张量和输出，统计持续吞吐和延迟 |
| [bench_fft_paths.py](fft_lesson/bench_fft_paths.py) / [bench_fftw_stages.py](fft_lesson/bench_fftw_stages.py) | 同帧跨平台前端及 FFTW 两个阶段的计时 |
| [hardware_atlas.py](fft_lesson/hardware_atlas.py) | 桌面生成八页架构图与 Visio 输入，无需板子、原始帧或权重 |

板上先读 [nx_front.cpp](nx_front.cpp) 的行 FFT 和批量列 FFT，再看 [nx_remap.cpp](nx_remap.cpp) 与 [nx_pipeline.py](nx_pipeline.py) 的单元系数和跨帧调度。检测模型、运行库和录制文件需要在本地准备。采集驱动不参与这些回放。
