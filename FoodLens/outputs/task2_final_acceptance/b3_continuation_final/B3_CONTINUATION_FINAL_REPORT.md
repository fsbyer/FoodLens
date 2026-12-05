# B3 续训最终验收与任务二测试前冻结

本地读取下载的续训产物，在固定 414 盘验证集完成审计、复算和校准诊断。没有读取正式测试集，没有训练或调参。

## 产物完整性与训练结果

E4/E5 Adapter、adapter config、optimizer/scheduler/RNG 状态、两轮日志及 414 条 BF16 预测均完整；E3/E4/E5 的预测 ID 和嵌入目标与同一验证清单一致。两轮各 147 次更新，共 294 次；非有限值事件、跳过窗口、丢弃样本均为 0。云端最后汇总阶段缺失 `scripts.summarize_task2_midterm`，已在本地用项目评价模块完成同口径复算。

## 冻结规则下的 B3 候选比较

JSON/Schema 必须 100%；先按食材 F1、固定分母重量 MAE、固定分母重量 MSE 与五项盘级 MSE 做 Pareto 筛选，再按对 E3 的等权几何平均比值选优。CIDEr-D 仅报告，不参与选模。三候选都在 Pareto 前沿；E4 的综合分最高，因此最终 checkpoint 冻结为 E4。

| 候选 | F1 | 质量加权 Recall | 固定 MAE/MSE (g/g²) | Union MAE/MSE (g/g²) | 选模几何分 |
|---|---:|---:|---:|---:|---:|
| B3-Epoch3-BF16 | 0.5392 | 0.6730 | 1.1314/92.66 | 31.45/2575.94 | 1.0000 |
| B3-Continue2-Stable-E1 | 0.5241 | 0.6668 | 1.1542/92.27 | 31.56/2523.08 | 1.0302 |
| B3-Continue2-Stable-E2 | 0.5253 | 0.6671 | 1.1537/92.90 | 31.57/2542.33 | 1.0006 |

| 候选 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | JSON/Schema | Precision/Recall/F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B3-Epoch3-BF16 | 0.6123 | 0.4848 | 0.4069 | 0.3320 | 0.4060 | 0.6482 | 0.4740 | 1.000/1.000 | 0.6060/0.4856/0.5392 |
| B3-Continue2-Stable-E1 | 0.6182 | 0.4888 | 0.4093 | 0.3329 | 0.4090 | 0.6499 | 0.4918 | 1.000/1.000 | 0.5845/0.4750/0.5241 |
| B3-Continue2-Stable-E2 | 0.6186 | 0.4888 | 0.4095 | 0.3333 | 0.4097 | 0.6497 | 0.5034 | 1.000/1.000 | 0.5859/0.4761/0.5253 |

| 候选 | 盘级字段 | MAE | MSE | PMAE |
|---|---|---:|---:|---:|
| B3-Epoch3-BF16 | total_weight_g | 59.723 | 8287.507 | 24.551% |
| B3-Epoch3-BF16 | total_calories_kcal | 99.477 | 22635.753 | 33.574% |
| B3-Epoch3-BF16 | protein_g | 7.546 | 163.675 | 33.541% |
| B3-Epoch3-BF16 | fat_g | 6.950 | 117.318 | 46.468% |
| B3-Epoch3-BF16 | carbohydrate_g | 6.116 | 93.127 | 31.456% |
| B3-Continue2-Stable-E1 | total_weight_g | 57.086 | 7402.909 | 23.467% |
| B3-Continue2-Stable-E1 | total_calories_kcal | 96.816 | 21327.896 | 32.676% |
| B3-Continue2-Stable-E1 | protein_g | 7.345 | 148.432 | 32.650% |
| B3-Continue2-Stable-E1 | fat_g | 6.828 | 113.465 | 45.651% |
| B3-Continue2-Stable-E1 | carbohydrate_g | 6.148 | 95.112 | 31.617% |
| B3-Continue2-Stable-E2 | total_weight_g | 59.468 | 8150.360 | 24.446% |
| B3-Continue2-Stable-E2 | total_calories_kcal | 99.131 | 22115.135 | 33.457% |
| B3-Continue2-Stable-E2 | protein_g | 7.400 | 152.189 | 32.894% |
| B3-Continue2-Stable-E2 | fat_g | 6.876 | 115.669 | 45.969% |
| B3-Continue2-Stable-E2 | carbohydrate_g | 6.217 | 100.298 | 31.976% |

误差分解（g 总量）E3/E4/E5 漏检重量：30432.8/31008.5/30979.3；误报重量：24913.0/25736.1/25458.8；匹配食材绝对重量误差：18195.7/18273.6/18548.3。

## E4 重新拟合的五折 OOF 盘级校准

系数仅由 E4 的验证预测重新拟合。五个盘级 MSE 均下降；PMAE 在总重量、热量、蛋白、脂肪下降，碳水上升。跨折改善数：总重量 3/5、热量 5/5、蛋白 5/5、脂肪 4/5、碳水 2/5。校准后的 CIDEr-D 从 
0.4918 降至 0.4604，因此保留校准为次级、预先登记的数值推理变体，原始 E4 仍是主输出。测试时同时保存两种输出，不能根据测试结果二选一。逐食材重量不校准；给总重量因子乘 item weight 会使 Union MAE/MSE 增加 2.77 g / 406.7 g²。

| 盘级字段 | E4 原始 OOF PMAE | E4 校准 OOF PMAE | 差值 (百分点) | Full-val 测试系数 |
|---|---:|---:|---:|---:|
| total_weight_g | 23.467% | 21.904% | -1.563 | 1.198467 |
| total_calories_kcal | 32.676% | 27.353% | -5.323 | 1.363285 |
| protein_g | 32.650% | 28.551% | -4.099 | 1.321927 |
| fat_g | 45.651% | 41.933% | -3.718 | 1.660731 |
| carbohydrate_g | 31.617% | 32.727% | +1.109 | 1.199550 |

## 最终冻结与正式测试准备

- B3 主 checkpoint：`outputs/qwen3vl_qlora_continue2_stable/epoch_01`，Adapter SHA-256 `b3f7dddb9900b7d4f1e3ac94bd769ff473c774bf3ca4d5a4fbff308c3683e337`。BF16、greedy deterministic、max_new_tokens=256、图像像素边界 200704/401408、推理 batch=4。
- B3 主输出采用 E4 原始盘级数值；E4 校准版作为单独预登记分析变体，使用上表全验证集系数，仅作用于五个盘级字段，不动 items 重量。校准系数来自 E4，不复用 E3。
- 正式测试统一使用原冻结的 506 个样本范围：B1 保持数值约束配置；B2 Zero-shot BF16；B3 E4 BF16（原始及校准两套预登记输出）；B4 保持冻结 checkpoint 和验证阈值 0.400。所有变体对同一测试样本集合生成结果，测试只计分，不选模、不调阈值、不改系数。
- B1/B4 当前推理入口仍需确认具备固定 test split 与确认保护；现有冻结协议已记录此执行缺口。测试前补齐受保护入口并静态检查命令；本次没有读取测试清单或图片。

## 文件

- 全任务二更新完整指标表：`task2_final_complete_metrics_with_b3_continuation.csv`。
- B3 三候选和 E4 校准 OOF 对照：`b3_continuation_complete_metrics.csv` 与 `comparison.json`。
- 产物审计：`b3_continuation_artifact_audit.json`。
- 校准诊断/参数/OOF 预测：`e4_calibration/diagnostic.json`、`e4_calibration/b3_dish_numeric_calibration.json`、`e4_calibration/b3_dish_calibration_oof_predictions.jsonl`。
- 冻结测试协议：`FROZEN_TASK2_TEST_PROTOCOL_B3_FINAL.json`。
- 旧的 E3 校准文件及原完整指标表均保留；本报告引用的 E4 校准从头计算。
