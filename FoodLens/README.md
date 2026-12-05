# FoodLens

FoodLens 是 NNDL 课程设计的两项任务工程。根目录的 [工作空间说明](../WORKSPACE_LAYOUT.md) 记录老师原始资料与两套数据的关系；[最终结果索引](RESULTS_INDEX.md) 列出正式测试、最佳权重和关键分析。

## 工程结构

```text
FoodLens/
├── foodlens/{datasets,models,training,evaluation}/ # 数据适配、A/B 模型、训练和指标
├── scripts/                       # 准备、推理、审计及冻结评价入口
├── configs/                       # 正式训练、推理和测试冻结配置
├── data/
│   ├── external/food500_cap/      # 任务一来源标注、镜像 Parquet、模型输入图像
│   ├── processed/food500_cap/     # 任务一固定 split 和 train-only 词表
│   ├── processed/nutrition5k_student/ # 任务二 train-only 词表、tokenizer、统计量
│   ├── cloud_qwen3vl/              # 任务二 Qwen train/val 清单，不复制图片
│   ├── cloud_qwen3vl_final/        # 冻结的 506 行 test 推理清单，不复制图片
│   └── cache/{torch,open_clip}/    # 可复用的预训练视觉权重
├── checkpoints/                   # 正式模型及分析所需 best 权重、少量续训状态
├── outputs/                       # 正式测试、验证结果、训练历史和分析产物
├── cloud_results/                 # Qwen B2/B3 聚合云端结果、配置、训练历史
├── environment/                  # 本地环境快照
└── tools/jre/                     # 统一 caption 指标依赖的本地 Java
```

克隆后，各数据和权重目录只含 README 占位；原始数据、派生清单/词表/统计、缓存和模型权重须额外取得。FoodLens 的 test 推理清单不含真值，但仍含样本 ID 和图片路径，因此只保留本地。结果目录随仓库提供有效训练历史、聚合验证/测试结果、选模依据、运行元数据和不含原图的图表；逐样本预测、测试 ID、含图注意力/案例和权重不提交。Food-500 Cap 下载、Nutrition5k-student 获取及预处理入口见 `data/` 对应 README；固定 split、词表、统计和测试协议不得随意重建或改变。

## 模型与主要入口

- 任务一：A1 ResNet/GRU、A2 Grid Attention/GRU、A3 ViT/Transformer；最终增强为 A2-HR-320 和 A3-FT。训练入口 `python -m foodlens.training.train_caption --config <配置>`；冻结评价入口 `scripts/evaluate_captioning_frozen.py`。
- 任务二：B1 结构化 JSON 生成（自由或训练集数值约束解码）、B2 Qwen3-VL-8B 零样本、B3 QLoRA 与 E4 盘级校准、B4 多任务预测。B1/B4 训练入口分别为 `python -m foodlens.training.train_b1` 和 `python -m foodlens.training.train_b4`；Qwen 脚本为 `scripts/qwen3vl_infer.py`、`scripts/qwen3vl_sft.py`。Qwen base 模型从 Hugging Face 模型 ID 下载；B3-E4 adapter 不入 Git，需从获授权的团队存储取得。
- 固定测试命令及确认保护见 `configs/captioning_final_test.json`、`configs/nutrition5k_final_test_freeze.json`、`outputs/final_task2_test/FROZEN_TASK2_TEST_PROTOCOL.json`。最终预测只保存于 `outputs/final_acceptance_test/` 和 `outputs/final_task2_test/`。

## 环境

本机环境快照、虚拟环境及 `tools/jre/` 的实际文件不纳入 Git，仅保留 README。协作环境使用 `requirements.txt`，云端 Qwen 依赖另见 `requirements-qwen-cloud.txt`；A3-CLIP 额外依赖见 `requirements-clip.txt`。Linux/A100 的 Qwen 运行说明见 [CLOUD_QWEN3VL_GUIDE.md](CLOUD_QWEN3VL_GUIDE.md)。正式 METEOR/COCO-caption 评价还需 Java 运行时。

## 数据边界

训练词表和 B4 归一化统计仅由 train split 建立。所有模型选择、阈值和校准系数依据冻结的验证流程。test 标注仅用于最终冻结评价；逐样本 test 预测/ID 不在共享仓库中。不要重建 split、改变词表或以 test 结果调参。
