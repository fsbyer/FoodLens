# 预训练视觉权重缓存

配置中的 `data/cache/torch/` 保存 torchvision 预训练 ResNet/ViT 权重，`data/cache/open_clip/` 保存 A3-CLIP ViT-B-16 权重。模型配置设为预训练时，相应训练/推理入口会按配置下载到这些位置；无需复制进仓库。A3-CLIP 额外依赖见 `requirements-clip.txt`。缓存许可遵循各上游模型权重说明。
