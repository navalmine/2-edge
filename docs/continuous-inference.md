# 单 chunk 连续推理

`scripts/run_continuous_inference.py` 按前广角相机的实际帧时间戳回放一个 PhysicalAI-AV chunk。脚本加载一次模型，逐个处理有效 clip，并在每帧读取六路相机历史、20 个自车位姿和截至该帧的最新导航指令。缺少完整传感器窗口或导航的帧计入跳过统计。

## 在 `lab-gpu` 上运行

```bash
ssh lab-gpu
cd ~/git/2-edge
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
EDGE_PYTHON=/data_6/ph/alpamayo2-edge-env/.venv/bin/python
```

共享环境包含 Python 3.12、CUDA 版 PyTorch 和 PhysicalAI-AV SDK。自行安装时，可在仓库根目录运行 `uv sync --locked --extra dataset`，然后使用 `uv run --extra dataset python` 启动脚本。

先用少量帧验证数据、权重和 GPU。下面的命令将物理 GPU 0 映射为进程内的 `cuda:0`。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  "$EDGE_PYTHON" scripts/run_continuous_inference.py \
  --data-root /data_6/ph/data/physicalai \
  --chunk 341 \
  --model-id /data_6/ph/model/Alpamayo2-Edge \
  --local-files-only \
  --gpu 0 \
  --max-frames 5 \
  --output outputs/chunk-0341-gpu0-smoke
```

跑完整 chunk 时省略 `--max-frames 5`，并改用一个单独的输出目录。用 `nvidia-smi -i 0` 查看指定 GPU 的健康和占用情况。要切换物理卡，可更改 `CUDA_VISIBLE_DEVICES`，也可以直接填 GPU UUID。只暴露一张卡时，进程中的编号始终为 `0`，所以 `--gpu 0` 保持不变。

## 命令行参数

| 参数 | 用法 |
| --- | --- |
| `--data-root` | 接受数据根目录或单个 `chunk-XXXX` 目录。默认使用 `/data_6/ph/data/physicalai`，该目录不存在时使用仓库旁的 `../.data/physicalai`。 |
| `--chunk 341` | 使用数据根目录时，打开 `chunk-0341`。直接给 chunk 目录时，可由其 `plan.json` 提供 ID。 |
| `--model-id` | 必填。接受本地权重路径或 Hugging Face 模型 ID。`--local-files-only` 使用本地权重或缓存。 |
| `--gpu N` | 选择进程内可见的逻辑 CUDA 卡，等价于 `--device cuda:N`。两种参数选一种。默认 `cuda:0`。 |
| `--device cpu` | 使用 CPU。CUDA 默认用 `bfloat16`，CPU 默认用 `float32`，可用 `--dtype` 覆盖。 |
| `--max-frames N` | 最多尝试 N 帧，包含失败帧。默认遍历所有可推理帧。 |
| `--max-generation-length N` | 单帧生成 token 的上限，默认 256。 |
| `--output` | 报表和轨迹目录。默认在 `outputs/` 下按 UTC 时间创建新目录。 |

数据根目录中的各个 chunk 目录应包含 `features.csv`、`clip_index.parquet`、`navigation/navigation.parquet`、模型所需的六路相机 ZIP 和 egomotion ZIP。本地数据由 SDK 读取。

## 查看结果

`report.json` 中的 `frames` 记录尝试过的每帧，包括 clip ID、从零开始的原始帧序号、微秒时间戳、导航指令、结果和耗时。`clips` 记录各 clip 的参考帧数、跳过原因和处理计数。成功帧的 `prediction` 指向 `predictions/<clip_id>/<t0_us>.safetensors`，其中保存轨迹坐标、旋转和生成 token ID。

| `timings_ms` 字段 | 计时范围 |
| --- | --- |
| `load` | 读取并对齐相机帧和自车历史。 |
| `encode` | 输入编码与视觉编码之和，细项为 `input_encode` 和 `vision_encode`。 |
| `prefill` | 构建提示词 KV cache，视觉编码单独计入 `encode`。 |
| `decode` | 生成推理文本并补齐供动作专家使用的 KV cache。 |
| `action` | 准备专家输入、采样动作并转换为轨迹。 |
| `postprocess` | 解码文本、检查轨迹并把预测复制回 CPU。 |
| `total` | 从加载该帧到后处理结束的墙钟时间。模型加载和轨迹写盘在计时范围之外。 |

GPU 每个阶段边界都会同步，避免把异步计算归入下一阶段。`timing_summary_ms` 汇总成功帧的均值、P50 和 P95，报表同时记录逻辑设备、GPU UUID 和 `CUDA_VISIBLE_DEVICES`。报表在首帧、每 100 帧、每个 clip 结束和进程退出时更新。`frame_limit_reached` 表示达到短跑上限，`complete` 表示已遍历该 chunk。
