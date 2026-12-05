# Nutrition5k-student 标注

此目录放老师提供的课程子集标注：`train.jsonl`、`val.jsonl`、`test.jsonl`（分别为 2,338、414、506 条）。文件不随仓库分发；请从课程渠道取得后直接放在本目录。不得用完整公开 Nutrition5k 替代这份固定课程子集，也不要改写划分或用测试标注调参。

FoodLens 的本地准备入口：从 `FoodLens/` 目录运行 `python scripts/check_nutrition5k_assets.py` 检查资源，`python scripts/prepare_nutrition5k.py --annotations-dir ../annotations --output-dir data/processed/nutrition5k_student` 只用训练 split 生成词表和归一化统计。若团队已提供固定处理文件，应复用并核对其版本，不要覆盖。
