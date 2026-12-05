# FoodLens 数据与资源

此目录是 FoodLens 数据和预训练资源的本地根目录。实际数据、清单、词表、统计量及缓存均由 `.gitignore` 排除，只保留各目录 README。取得课程数据或许可后，按以下路径放置：

- `external/food500_cap/`：官方 Food-500 Cap 标注和 ISIA Food-500 图片；下载及预处理见其 README。
- `processed/food500_cap/`、`processed/nutrition5k_student/`：固定 split、词表、tokenizer 和训练统计；优先从组内授权存储获取，或按子目录说明由固定训练数据生成。
- `cloud_qwen3vl/`、`cloud_qwen3vl_final/`：Nutrition5k-student 的 Qwen train/val 清单和冻结 test 推理清单；本地生成，不上传。
- `cache/`：torchvision 与 OpenCLIP 预训练视觉权重缓存；首次运行对应配置时下载。

所有测试相关处理遵循冻结协议；test 标签不得用于调参或选模。
