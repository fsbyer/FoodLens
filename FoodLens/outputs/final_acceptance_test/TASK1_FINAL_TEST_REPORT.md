# FoodLens 任务一正式测试结果

正式评价按已冻结的八组 checkpoint 与推理配置运行，没有根据测试结果改动参数。测试 manifest 有 4,940 张唯一图像；按既有记录，当前可用 `test_images` 中的 4,938 张统一参与八组评价。未提供替代图片。

## 测试集七项指标

| 配置 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1-Base-greedy | 0.2933 | 0.1425 | 0.0776 | 0.0433 | 0.1086 | 0.2524 | 0.2994 |
| A2-Base-greedy | 0.3491 | 0.1881 | 0.1101 | 0.0655 | 0.1293 | 0.2907 | 0.5254 |
| A3-Base-greedy | 0.3337 | 0.1747 | 0.1010 | 0.0599 | 0.1242 | 0.2773 | 0.4637 |
| A2-HR-320-greedy | 0.3548 | 0.1931 | 0.1142 | 0.0689 | 0.1335 | 0.2962 | 0.5541 |
| A3-FT-greedy | 0.3385 | 0.1774 | 0.1021 | 0.0600 | 0.1265 | 0.2798 | 0.4682 |
| A1-Base-beam5-lp07 | 0.3083 | 0.1530 | 0.0849 | 0.0480 | 0.1083 | 0.2531 | 0.3309 |
| A2-HR-320-beam5-lp07 | 0.3449 | 0.1922 | 0.1164 | 0.0718 | 0.1349 | 0.2988 | 0.5921 |
| A3-FT-beam3-lp10 | 0.3335 | 0.1785 | 0.1045 | 0.0624 | 0.1271 | 0.2807 | 0.4890 |

## 验证/测试 CIDEr-D 对照与推理时间

| 配置 | Val CIDEr-D (993) | Test CIDEr-D (4,938) | Test − Val | Test 推理秒 |
|---|---:|---:|---:|---:|
| A1-Base-greedy | 0.3029 | 0.2994 | -0.0035 (-1.2%) | 61.6 |
| A2-Base-greedy | 0.5487 | 0.5254 | -0.0233 (-4.2%) | 33.0 |
| A3-Base-greedy | 0.4862 | 0.4637 | -0.0225 (-4.6%) | 120.5 |
| A2-HR-320-greedy | 0.5911 | 0.5541 | -0.0370 (-6.3%) | 38.8 |
| A3-FT-greedy | 0.5198 | 0.4682 | -0.0517 (-9.9%) | 117.6 |
| A1-Base-beam5-lp07 | 0.3284 | 0.3309 | +0.0024 (+0.7%) | 53.2 |
| A2-HR-320-beam5-lp07 | 0.6228 | 0.5921 | -0.0307 (-4.9%) | 55.0 |
| A3-FT-beam3-lp10 | 0.5661 | 0.4890 | -0.0772 (-13.6%) | 145.5 |

![Validation and test CIDEr-D comparison](validation_test_cider.png)

## 结论

- A2-HR-320 在两套划分上均保持领先：Greedy 的 CIDEr-D 为 Val 0.5911 / Test 0.5541；Beam-5、lp=0.7 为 Val 0.6228 / Test 0.5921。高分辨率 A2 的优势能泛化到测试集，测试集分数低于验证集但排序领先。
- A2-Base Greedy 的测试 CIDEr-D 为 0.5254，A3-Base 为 0.4637，A3-FT Greedy 为 0.4682。各自均延续验证集模型排序；A3-FT 的 Val→Test 降幅相对更大（Greedy 0.0517，Beam 0.0772），且 A3-FT 相对 A3-Base Greedy 的优势从验证集 0.0336 收窄至测试集 0.0045，表明该微调收益泛化较弱。
- Beam 对三个预设模型的 CIDEr-D 在测试集均高于对应 Greedy：A1 +0.0315、A2-HR-320 +0.0380、A3-FT +0.0208。A2-HR-320 Beam-5 为八组总体最佳。
- 测试集 BLEU-1 至 BLEU-4、METEOR、ROUGE-L 与 CIDEr-D 的完整验证/测试数值和逐指标差值见 `validation_test_comparison.csv`。
- 八组推理时间合计约 625.3 秒（模型推理计时之和），RTX 4060 Laptop GPU；每组显存峰值、生成长度与权重信息保存在 `summary.json`。

## 冻结 checkpoint 与解码配置

| 评价组 | Checkpoint（epoch） | 图像尺寸 | 解码 |
|---|---|---:|---|
| A1-Base-greedy | `checkpoints/a1_food500/best.pt` (epoch 21) | 224 | Greedy |
| A2-Base-greedy | `checkpoints/a2_food500_8gb/best.pt` (epoch 21) | 224 | Greedy |
| A3-Base-greedy | `checkpoints/a3_food500_8gb/best.pt` (epoch 25) | 224 | Greedy |
| A2-HR-320-greedy | `checkpoints/a2_food500_hr320_8gb/best.pt` (epoch 27) | 320 | Greedy |
| A3-FT-greedy | `checkpoints/a3_food500_ft4_8gb/best.pt` (epoch 27) | 224 | Greedy |
| A1-Base-beam5-lp07 | `checkpoints/a1_food500/best.pt` (epoch 21) | 224 | Beam-5, lp=0.7 |
| A2-HR-320-beam5-lp07 | `checkpoints/a2_food500_hr320_8gb/best.pt` (epoch 27) | 320 | Beam-5, lp=0.7 |
| A3-FT-beam3-lp10 | `checkpoints/a3_food500_ft4_8gb/best.pt` (epoch 27) | 224 | Beam-3, lp=1.0 |

冻结配置文件：`configs/captioning_final_test.json`。实际运行命令：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_captioning_frozen.py --split test --confirm-test --output-dir outputs\final_acceptance_test
```

## 成功与失败案例

本地案例检查显示，模型能够概括部分食物的类别与外观，但仍存在细粒度类别混淆和重复生成。逐样本图片、参考文本及生成文本含测试数据，仅保留在本地，不纳入共享仓库。

## 运行记录与产物

- 评价图片根目录：`FoodLens/data/external/food500_cap/test_images/`（仓库不含该数据）。
- 两张不可用图像按冻结审计统一排除，每组均为 4,938 张；样本文件名仅保留在本地审计记录。
- 所有权重、图像尺寸、词表 hash、完整逐行预测、每组推理时间和 CUDA 峰值见本地 `summary.json` 与 `predictions.jsonl`（不纳入共享仓库）；聚合七项指标见同目录 `metrics.csv`。
- 评分统一使用 COCO-caption PTBTokenizer 与项目 BLEU-1～4、METEOR、ROUGE-L、CIDEr-D 实现。模型选择或推理配置没有再基于测试集调整。
