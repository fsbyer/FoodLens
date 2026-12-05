# Qwen train/validation 清单

此目录本地保存 B2/B3 使用的 Nutrition5k-student train/val JSONL 清单和训练集词表；清单含课程数据的样本路径及目标字段，因此不进入 Git。准备好根目录课程数据和固定处理文件后，从 `FoodLens/` 运行：

```bash
python scripts/prepare_qwen3vl_data.py --annotations-dir ../annotations --output-dir data/cloud_qwen3vl --splits train val
```

此命令只准备 train/val。不要把目标字段或逐样本预测提交到共享仓库。
