"""B4 ViT multi-task ingredient classification and nutrition regression model."""
from __future__ import annotations

from torch import nn

from foodlens.models.a3_vit_transformer import ViTPatchEncoder


class B4NutritionNet(nn.Module):
    def __init__(self, num_ingredients: int, *, backbone_name: str = "vit_b_16",
                 dropout: float = 0.2, pretrained: bool = True,
                 unfreeze_layers=(), encoder: nn.Module | None = None):
        super().__init__()
        if num_ingredients < 1:
            raise ValueError("num_ingredients must be positive")
        self.encoder = encoder or ViTPatchEncoder(pretrained=pretrained, backbone_name=backbone_name)
        feature_dim = int(self.encoder.output_dim)
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.ingredient_head = self._head(feature_dim, num_ingredients, dropout)
        self.item_mass_head = self._head(feature_dim, num_ingredients, dropout)
        self.dish_nutrition_head = self._head(feature_dim, 5, dropout)
        self.set_encoder_trainable_layers(unfreeze_layers)

    @staticmethod
    def _head(input_dim: int, output_dim: int, dropout: float):
        hidden_dim = min(512, input_dim)
        return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                             nn.Linear(hidden_dim, output_dim))

    def set_encoder_trainable_layers(self, layers=()):
        if hasattr(self.encoder, "set_trainable_layers"):
            self.encoder.set_trainable_layers(layers)

    def encoder_parameters(self):
        return self.encoder.parameters()

    def head_parameters(self):
        for name, parameter in self.named_parameters():
            if not name.startswith("encoder."):
                yield parameter

    def forward(self, images):
        patch_tokens, grid_shape = self.encoder(images)
        pooled = self.feature_norm(patch_tokens.mean(dim=1))
        features = self.dropout(pooled)
        return {
            "ingredient_logits": self.ingredient_head(features),
            "item_mass_normalized": self.item_mass_head(features),
            "dish_nutrition_normalized": self.dish_nutrition_head(features),
            "grid_shape": grid_shape,
        }
