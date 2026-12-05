# NNDL 课程设计工作空间

## 目录

```text
NNDL大作业/
├── annotations/                 # Nutrition5k-student 标注（本地；Git 仅有 README）
├── images/                      # 对应图片（本地；Git 仅有 README）
├── course_materials/            # 老师提供资料（本地；Git 仅有 README）
├── FoodLens/
│   ├── foodlens/ scripts/ configs/ tests/ # 工程源码、入口、配置、测试
│   ├── data/                    # raw/processed/cache 为本地资源，Git 保留目录说明
│   ├── checkpoints/             # 本地自训权重；Git 保留说明和结果索引
│   ├── outputs/                 # 有效训练历史、指标、协议、分析和图表
│   ├── cloud_results/           # B2/B3 聚合云端结果/配置；不含模型和逐样本预测
│   ├── environment/ tools/      # 本地环境快照和 JRE；Git 保留说明
│   └── README.md RESULTS_INDEX.md CLOUD_QWEN3VL_GUIDE.md
└── reports/README.md             # 中期报告预留位置；尚未撰写
```

`annotations/` 与 `images/` 保留在工作空间根目录，因为 FoodLens 的 Nutrition5k 训练、推理和 Qwen 数据清单沿用 `../annotations`、`../images` 相对路径。原始 split 和文件名没有移动或改写。

## 数据关系

- **Nutrition5k-student（任务二）**：根目录 `annotations/{train,val,test}.jsonl` 有 2,338/414/506 条记录；根目录 `images/{train,val,test}/` 共 3,258 张 PNG。B1、B4 读取这套原始数据。`FoodLens/data/processed/nutrition5k_student/` 保存从训练集派生的食材词表、B1 tokenizer、B4 归一化统计量；`FoodLens/data/cloud_qwen3vl/` 保存 Qwen B2/B3 的 train/val JSONL 清单，`FoodLens/data/cloud_qwen3vl_final/` 保存最终推理用的 506 条无真值 test 清单和摘要。两处清单都引用根目录图片，不复制图片；冻结评价入口读取根目录 test 标注计算结果。
- **Food-500 Cap（任务一）**：官方 Food-500 Cap 标注和 ISIA Food-500 图片放在 `FoodLens/data/external/food500_cap/`；固定模型输入清单和训练词表在 `FoodLens/data/processed/food500_cap/`。`images/` 为模型训练/验证实际读取的图像，冻结测试配置单独读取 `test_images/`。本地镜像 Parquet 仅用于来源追溯/数据审计，不是官方来源，也不是常规训练的必要输入。测试图像 4,938/4,940 可用，缺失的两张不作替换。下载与固定预处理命令见该数据目录 README。
- **老师提供的教学材料**：课设说明 PDF、Flickr8k 示例 Notebook、NumPy/PyTorch 基础 Notebook 在 `course_materials/`。Nutrition5k 的描述性分析和图表在 `reports/nutrition5k_eda/`，不参与模型训练或选模。

## 关键文件

- `FoodLens/README.md`：项目模型、数据路径、环境和运行入口。
- `FoodLens/RESULTS_INDEX.md`：最终模型、正式测试结果、权重和选模依据的位置。
- `FoodLens/outputs/` 与 `FoodLens/cloud_results/`：Git 保留有效训练历史、验证/测试聚合指标、运行配置/元数据、分析和可共享图表；逐样本预测/ID、样本级标签衍生表、权重及含原图案例图由 `.gitignore` 排除。
- `reports/archive_manifest.csv`：仅本地使用的历史文件位置索引；含机器路径，不纳入 Git。
