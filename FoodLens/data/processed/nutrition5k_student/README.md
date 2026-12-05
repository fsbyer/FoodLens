# Nutrition5k-student 固定处理文件

预期文件为 `ingredient_vocab.json`、`b1_json_tokenizer.json`、`b4_target_stats.json` 和准备摘要，均从根目录老师提供的 `annotations/train.jsonl` 生成；公开完整 Nutrition5k 不能替代课程子集。处理文件不随 Git 提供。优先向组内获取实验时固定版本；若需重建，从 `FoodLens/` 运行 `python scripts/prepare_nutrition5k.py --annotations-dir ../annotations --output-dir data/processed/nutrition5k_student`，仅使用训练 split 并核对原有文件/哈希。
