# 冻结 Qwen test 推理清单

此目录本地保存 506 条冻结 test 推理清单，不包含目标标签，但含课程样本 ID、图片路径和提示词，故不进入 Git。只有模型、阈值和校准已冻结后，才从 `FoodLens/` 运行：

```bash
python scripts/prepare_qwen3vl_data.py --annotations-dir ../annotations --output-dir data/cloud_qwen3vl_final --splits test --allow-test-manifest --prediction-only-manifest
```

仅用于冻结的最终推理；不得借此进行 test 调参、选模或修改评价协议。
