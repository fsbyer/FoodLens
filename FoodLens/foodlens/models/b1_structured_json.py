"""B1 structured JSON captioner, reusing the A3 ViT and Transformer decoder."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from foodlens.models.a3_vit_transformer import A3ViTTransformer


class B1StructuredJsonGenerator(A3ViTTransformer):
    """A3 architecture with the B1 Nutrition JSON tokenizer vocabulary."""


def load_a3_compatible_weights(model: B1StructuredJsonGenerator, checkpoint_path: str | Path):
    """Transfer A3 visual/decoder weights while skipping token-ID-specific layers."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = checkpoint["model"]
    target = model.state_dict()
    compatible = {}
    skipped = []
    token_specific = {"embedding.weight", "classifier.weight", "classifier.bias"}
    for name, value in source.items():
        if name in token_specific:
            skipped.append(name)
            continue
        if name == "decoder_position" and name in target and value.shape != target[name].shape:
            value = F.interpolate(value.float().transpose(1, 2), size=target[name].shape[1],
                                  mode="linear", align_corners=False).transpose(1, 2).to(target[name].dtype)
        if name in target and value.shape == target[name].shape:
            compatible[name] = value
        else:
            skipped.append(name)
    model.load_state_dict(compatible, strict=False)
    return {"source_checkpoint": str(checkpoint_path), "loaded_keys": sorted(compatible),
            "skipped_keys": sorted(skipped), "loaded_key_count": len(compatible)}

