# Food-500 Cap 固定处理文件

预期文件：`train.jsonl`、`val.jsonl`、`test.jsonl`、`vocab.json`、`split_manifest.json`。来源为 `../external/food500_cap/annotations/` 的官方 `finetune_data.json` 和 `evaluation_data.json`；模型图像输入位于 `../external/food500_cap/images/`，冻结测试图片另在 `../external/food500_cap/test_images/`。文件不随 Git 提供。

若未从组内取得冻结版本，从 `FoodLens/` 运行 `python scripts/prepare_food500.py --annotations-dir data/external/food500_cap/annotations --output-dir data/processed/food500_cap --seed 20261201 --val-fraction 0.05 --require-images --image-root data/external/food500_cap/images`。该命令读取完整官方评测标注生成测试清单；只允许在保持正式实验协议、不得测试集调参的前提下使用。
