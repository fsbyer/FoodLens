# FoodLens 最终实验索引

本文件只作项目导航和结果摘要，不是课程中期报告正文。两项正式测试均按冻结协议完成；仓库保留聚合指标和协议摘要，逐样本预测、标签及本地运行记录不纳入共享仓库。

## 任务一：Food-500 Cap 图像描述

测试使用固定 4,938 张可用测试图；两张缺失图片未替换。以下为测试 CIDEr-D，八组全部指标见 [`outputs/final_acceptance_test/metrics.csv`](outputs/final_acceptance_test/metrics.csv) 和 [正式测试说明](outputs/final_acceptance_test/TASK1_FINAL_TEST_REPORT.md)。

| 正式组 | 权重 | 解码 | 测试 CIDEr-D |
|---|---|---|---:|
| A1-Base | `checkpoints/a1_food500/best.pt` | Greedy | 0.2994 |
| A2-Base | `checkpoints/a2_food500_8gb/best.pt` | Greedy | 0.5254 |
| A3-Base | `checkpoints/a3_food500_8gb/best.pt` | Greedy | 0.4637 |
| A2-HR-320 | `checkpoints/a2_food500_hr320_8gb/best.pt` | Greedy | 0.5541 |
| A3-FT | `checkpoints/a3_food500_ft4_8gb/best.pt` | Greedy | 0.4682 |
| A1-Base | 同 A1-Base | Beam-5, lp=0.7 | 0.3309 |
| A2-HR-320 | 同 A2-HR-320 | Beam-5, lp=0.7 | **0.5921** |
| A3-FT | 同 A3-FT | Beam-3, lp=1.0 | 0.4890 |

A2-HR-320 在八组中取得最高测试 CIDEr-D；验证集 CIDEr-D 为 0.6228。该 best 权重、配置 `configs/a2_food500_hr320_8gb.yaml`、训练词表 `data/processed/food500_cap/vocab.json` 是后续 SCST 初始化所需的核心文件；权重和词表通过获授权的团队存储获取。A3-FT 有验证集收益，但测试集优势较小；A3-CLIP 官方预处理对照在验证集下降，相关本地诊断结果保留于本机。A2 注意力图与含测试图片的案例图也仅保留在本地，不进入共享仓库。

## 任务二：Nutrition5k-student 膳食结构化估计

固定测试集 506 张，八组完整结果见 [`outputs/final_task2_test/summary/test_metrics.csv`](outputs/final_task2_test/summary/test_metrics.csv)；完整冻结协议见 [`outputs/final_task2_test/FROZEN_TASK2_TEST_PROTOCOL.json`](outputs/final_task2_test/FROZEN_TASK2_TEST_PROTOCOL.json)。表中列出食材 F1、质量加权 Recall、union 逐食材重量 MAE 和 CIDEr-D；指标口径及其它数值字段在 CSV/JSON 中。

| 正式组 | 食材 F1 | 质量加权 Recall | Union 重量 MAE (g) | CIDEr-D |
|---|---:|---:|---:|---:|
| B1-Free | 0.4544 | 0.5442 | 253.54 | 0.4972 |
| B1-Numeric | 0.4649 | 0.6134 | 39.44 | 0.5462 |
| B2-ZeroShot | 0.4685 | 0.5415 | 53.48 | 0.6419 |
| B3-E4 | **0.5699** | **0.6971** | **29.34** | **0.7318** |
| B3-E4-Calibrated | **0.5699** | **0.6971** | **29.34** | 0.6033 |
| B4-Base | 0.3974 | 0.6021 | 37.24 | 0.1759 |
| B4-ClassWeighted | 0.4118 | 0.6358 | 36.73 | 0.2013 |
| Train-Stats-Baseline | 0.1071 | 0.0750 | 45.11 | 0.0275 |

B3-E4 是 validation Pareto/几何平均规则选出的主 adapter（先要求 JSON 和 schema 均为 100%；CIDEr-D 不参与选模）；E4 校准版只对五项盘级数值使用冻结系数，items 重量和食材输出不变。聚合 E3/E4/E5 验证比较及校准系数在 `outputs/task2_final_acceptance/b3_continuation_final/`。B1-Free 与 B1-Numeric 共用 B1-Continue30 权重，只改变解码限制；自由数值生成出现极端值，数值约束显著控制了误差。B4-ClassWeighted 的 F1 与重量误差有小幅改善，但不能据此声称所有任务指标均领先。

## 最终有效权重

| 模型 | 位置 | 用途 |
|---|---|---|
| A1 | `checkpoints/a1_food500/best.pt` | 任务一基线；由获授权的团队存储获取 |
| A2-Base | `checkpoints/a2_food500_8gb/best.pt` | A2 基线对照；由获授权的团队存储获取 |
| A2-HR-320 | `checkpoints/a2_food500_hr320_8gb/best.pt` | 任务一最佳；SCST 初始化；由获授权的团队存储获取 |
| A3-Base | `checkpoints/a3_food500_8gb/best.pt` | A3 基线对照；由获授权的团队存储获取 |
| A3-FT | `checkpoints/a3_food500_ft4_8gb/best.pt` | A3 微调候选；由获授权的团队存储获取 |
| B1-Continue30 | `checkpoints/b1_nutrition5k_student_continue30/best.pt` | B1-Free 与 B1-Numeric 共用；由获授权的团队存储获取 |
| B2-ZeroShot | `Qwen/Qwen3-VL-8B-Instruct`（Hugging Face） | 未在本地复制 base 权重 |
| B3-E4 | `cloud_results/FoodLens_B3_Continue2_Stable_Results/outputs/qwen3vl_qlora_continue2_stable/epoch_01/adapter_model.safetensors` | 后续挑战可复用；从获授权的团队存储获取；SHA-256 `b3f7dddb9900b7d4f1e3ac94bd769ff473c774bf3ca4d5a4fbff308c3683e337` |
| B3-E4 校准 | `outputs/task2_final_acceptance/b3_continuation_final/e4_calibration/b3_dish_numeric_calibration.json` | 盘级数值校准，不替代原始 adapter |
| B4-Base | `checkpoints/b4_nutrition5k_student/best.pt` | B4 基线；由获授权的团队存储获取 |
| B4-ClassWeighted | `checkpoints/b4_nutrition5k_student_pos_weight_raw/best.pt` | 测试冻结的类别加权候选；由获授权的团队存储获取 |

模型权重、逐样本预测/ID、样本级诊断表和含原图案例保留在本地，不纳入 Git。有效训练历史、运行配置、聚合验证/测试结果、分析记录和可共享图表随仓库保留；非入选试验的结论与必要汇总见本索引及 `outputs/task2_final_acceptance/b3_continuation_final/`。训练集统计基线的正式结果在任务二测试 CSV 中。
