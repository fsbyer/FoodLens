# B2/B3 AutoDL 云端部署与训练

适用实例：单张 A100-PCIe 40GB、10 vCPU、72GB 内存、PyTorch 2.8.0、Python 3.12、CUDA 12.8；系统盘 30GB、数据盘 50GB。B2 是 Qwen3-VL-8B-Instruct 零样本验证基线，B3 是原定 NF4 + BF16 QLoRA 微调。配置、数据划分、训练轮数和模型方案均沿用现有实验设计。

## 当前源码与数据入口

本工作区不再保留旧的 B2/B3 部署 ZIP，也没有在本次目录整理中重新打包。旧包中的 2,752 张 train/val 图片与父目录原图逐张相同；B2/B3 的脚本、配置和清单仍保留在本项目。若后续需要上云，应从当前源码树准备部署文件，并让项目根目录的 `../images/` 指向原始 Nutrition5k 图片。`data/cloud_qwen3vl/{train,val}.jsonl` 仅含训练与验证行；最终 test 清单单独位于 `data/cloud_qwen3vl_final/`，不属于训练包。

## 检查兼容现有镜像

在 AutoDL 实例中，以下命令从已放置好的项目目录执行；本指南不生成或上传部署包：

```bash
cd /root/autodl-tmp/B2_B3_AutoDL/FoodLens

# 模型缓存、虚拟环境、训练输出都放在 50GB 数据盘。
export HF_HOME=/root/autodl-tmp/.cache/huggingface
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" /root/autodl-tmp/.venvs

# 继承镜像现有 PyTorch，避免复制/重装 torch。
python3 -m venv --system-site-packages /root/autodl-tmp/.venvs/qwen3vl
source /root/autodl-tmp/.venvs/qwen3vl/bin/activate
python - <<'PY'
import torch
print("torch:", torch.__version__, "CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16:", torch.cuda.is_bf16_supported())
    print("VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
assert torch.__version__.startswith("2.8.0"), "Expected the existing PyTorch 2.8.0 image"
assert torch.version.cuda == "12.8", "Expected the existing CUDA 12.8 PyTorch build"
assert torch.cuda.is_available(), "CUDA is unavailable"
assert torch.cuda.is_bf16_supported(), "A100 should support BF16"
PY

# 清单只包含 train/val；检查数量和图片路径。
python - <<'PY'
import json
from pathlib import Path
for split, expected in (("train", 2338), ("val", 414)):
    rows = [json.loads(x) for x in Path(f"data/cloud_qwen3vl/{split}.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert len(rows) == expected, (split, len(rows), expected)
    missing = [r["image"] for r in rows if not (Path("..") / r["image"]).is_file()]
    assert not missing, (split, missing[:3])
    print(f"{split}: {len(rows)} rows; all images present")
PY

# 安装 Qwen 相关库；requirements 文件不包含 torch，满足版本范围的已有库会复用。
python -m pip install -r requirements-qwen-cloud.txt

# COCO-caption 的 PTB/METEOR 评估需要 Java；已有 Java 时不重复安装。
java -version || (apt-get update && apt-get install -y openjdk-17-jre-headless)

# 安装后确认运行栈和 bnb 导入。
python - <<'PY'
import torch, transformers, accelerate, peft, bitsandbytes
print("torch", torch.__version__, "transformers", transformers.__version__)
print("accelerate", accelerate.__version__, "peft", peft.__version__, "bitsandbytes", bitsandbytes.__version__)
PY
df -h / /root/autodl-tmp
```

模型文件将从 Hugging Face 首次下载到数据盘缓存；确认实例可访问 `Qwen/Qwen3-VL-8B-Instruct`。如模型仓库要求认证，先在当前虚拟环境登录 Hugging Face。不要把缓存挪回 30GB 系统盘。

## B2：零样本验证基线

先用一张 train 图检查模型加载和生成，再跑固定的 414 张 validation。不要用 test 调参或选模型。

```bash
python scripts/qwen3vl_cloud_preflight.py --mode zero-shot \
  --output outputs/qwen3vl_preflight/b2_zero_shot.json

python scripts/qwen3vl_infer.py \
  --run-name b2_zero_shot --split val \
  --image-root .. --output-dir outputs/qwen3vl_inference
```

## B3：NF4 + BF16 QLoRA

保留 `configs/qwen3vl_qlora_cloud.yaml` 原定设置：NF4 双重量化、BF16、LoRA rank 16 / alpha 32、gradient accumulation 16、3 个 epoch、每轮用 validation CIDEr-D 选择 best adapter。A100 支持 BF16。先用一张 train 图执行一次前向/反向显存预检，再启动正式训练：

```bash
python scripts/qwen3vl_cloud_preflight.py --mode qlora \
  --output outputs/qwen3vl_preflight/b3_qlora.json

python scripts/qwen3vl_sft.py --config configs/qwen3vl_qlora_cloud.yaml
```

每轮 adapter、validation 结果和续训状态保存在 `outputs/qwen3vl_qlora/epoch_XX/`；按 validation CIDEr-D 选中的 adapter 在 `outputs/qwen3vl_qlora/best_adapter/`。若作业中断，使用最近完整 epoch 恢复，例如：

```bash
python scripts/qwen3vl_sft.py \
  --config configs/qwen3vl_qlora_cloud.yaml \
  --resume outputs/qwen3vl_qlora/epoch_01
```

训练完成后，用 best adapter 在同一 validation split 做确定性推理并保存统一指标：

```bash
python scripts/qwen3vl_infer.py \
  --run-name b3_qlora_best --split val \
  --adapter outputs/qwen3vl_qlora/best_adapter --quantized \
  --image-root .. --output-dir outputs/qwen3vl_inference
```

指标和日志输出包括 JSON/schema 有效率、食材 Precision/Recall/F1、营养字段与逐食材重量误差，以及 BLEU、METEOR、ROUGE-L、CIDEr-D。保留整个 `outputs/qwen3vl_qlora/`、`outputs/qwen3vl_inference/` 和 preflight JSON；重要文件从数据盘另行备份。此部署包不带测试集，也没有 test 评估命令。
