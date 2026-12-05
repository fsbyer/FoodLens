"""Model factory used by the shared checkpoint inspection utility."""
from __future__ import annotations

from foodlens.models.a1_cnn_gru import A1CNNGRU
from foodlens.models.a2_cnn_attention_gru import A2CNNGridAttentionGRU
from foodlens.models.a3_vit_transformer import A3ViTTransformer


def build_caption_model(config: dict, vocab_size: int, pad_id: int, *, pretrained: bool | None = None):
    model_cfg = config["model"]
    data_cfg = config["data"]
    name = model_cfg.get("name", "a1_cnn_gru")
    use_pretrained = bool(model_cfg.get("pretrained", True)) if pretrained is None else pretrained
    if name == "a1_cnn_gru":
        return A1CNNGRU(vocab_size, pad_id, int(model_cfg["embedding_dim"]),
                        int(model_cfg["hidden_dim"]), float(model_cfg["dropout"]), use_pretrained)
    if name == "a2_cnn_grid_attention_gru":
        return A2CNNGridAttentionGRU(
            vocab_size, pad_id,
            embedding_dim=int(model_cfg.get("embedding_dim", 512)),
            hidden_dim=int(model_cfg.get("hidden_dim", 512)),
            attention_dim=int(model_cfg.get("attention_dim", 512)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            dropout=float(model_cfg.get("dropout", 0.3)),
            pretrained=use_pretrained,
            backbone_name=str(model_cfg.get("backbone_name", "resnet50")),
        )
    if name == "a3_vit_transformer":
        return A3ViTTransformer(
            vocab_size, pad_id,
            d_model=int(model_cfg.get("d_model", 512)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            decoder_layers=int(model_cfg.get("decoder_layers", 4)),
            feedforward_dim=int(model_cfg.get("feedforward_dim", 2048)),
            max_length=int(model_cfg.get("max_length", data_cfg["max_caption_length"])),
            dropout=float(model_cfg.get("dropout", 0.1)),
            pretrained=use_pretrained,
            backbone_name=str(model_cfg.get("backbone_name", "vit_b_16")),
            pretrained_cache_dir=str(config.get("paths", {}).get("weights_cache_dir", "data/cache/torch")),
            clip_input_normalization=str(model_cfg.get("clip_input_normalization", "imagenet")),
        )
    raise ValueError(f"Unknown caption model name: {name}")
