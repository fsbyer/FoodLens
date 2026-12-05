"""A3: pretrained ViT-B/16 patch tokens and a causal Transformer decoder."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from foodlens.models.decoding import pack_sample, suppress_caption_special_tokens


class ViTPatchEncoder(nn.Module):
    SUPPORTED = {"vit_b_16": 16, "vit_b_32": 32, "vit_l_16": 16, "vit_l_32": 32,
                 "clip_vit_b_16": 16}

    def __init__(self, pretrained: bool = True, backbone_name: str = "vit_b_16",
                 pretrained_cache_dir: str | None = None,
                 clip_input_normalization: str = "imagenet"):
        super().__init__()
        if backbone_name not in self.SUPPORTED:
            raise ValueError(f"Unsupported A3 backbone: {backbone_name}; choose from {sorted(self.SUPPORTED)}")
        self.backbone_name = backbone_name
        self.patch_size = self.SUPPORTED[backbone_name]
        self.is_clip = backbone_name == "clip_vit_b_16"
        if clip_input_normalization not in {"imagenet", "clip"}:
            raise ValueError("clip_input_normalization must be 'imagenet' or 'clip'")
        self.clip_input_normalization = clip_input_normalization
        if self.is_clip:
            try:
                import open_clip
            except ImportError as exc:
                raise ImportError("A3-CLIP requires the optional open_clip_torch package") from exc
            self.backbone = open_clip.create_model(
                "ViT-B-16-quickgelu", pretrained="openai" if pretrained else None, device="cpu",
                cache_dir=pretrained_cache_dir, require_pretrained=pretrained,
            ).visual
            # Captioning consumes spatial transformer tokens. The CLIP image-level
            # projection is unused because A3 has its own learned visual projection.
            self.backbone.proj = None
            self.output_dim = int(self.backbone.positional_embedding.shape[-1])
            self.base_grid = int(round((self.backbone.positional_embedding.shape[0] - 1) ** 0.5))
            self.register_buffer("imagenet_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("imagenet_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("clip_mean", torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("clip_std", torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1), persistent=False)
        else:
            weights = models.get_model_weights(backbone_name).DEFAULT if pretrained else None
            self.backbone = models.get_model(backbone_name, weights=weights)
            self.output_dim = int(self.backbone.hidden_dim)
            self.backbone.heads = nn.Identity()
            self.base_grid = self.backbone.image_size // self.patch_size
        self.trainable_layers: tuple[str, ...] = ()
        self.set_trainable_layers(())

    def set_trainable_layers(self, layers=()) -> None:
        layers = tuple(layers)
        if self.is_clip:
            valid = {"conv1", "class_embedding", "pos_embedding", "ln"}
            valid.update(f"layers.{index}" for index in range(len(self.backbone.transformer.resblocks)))
        else:
            valid = {"conv_proj", "class_token", "pos_embedding", "ln"}
            valid.update(f"layers.{index}" for index in range(len(self.backbone.encoder.layers)))
        unknown = set(layers) - valid
        if unknown:
            raise ValueError(f"Unknown ViT encoder components: {sorted(unknown)}")
        self.trainable_layers = layers
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for name in layers:
            if name.startswith("layers."):
                layer_index = int(name.split(".")[1])
                module = (self.backbone.transformer.resblocks[layer_index] if self.is_clip
                          else self.backbone.encoder.layers[layer_index])
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
            elif name == "ln":
                module = self.backbone.ln_post if self.is_clip else self.backbone.encoder.ln
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
            elif name in {"class_token", "class_embedding", "pos_embedding"}:
                parameter = (self.backbone.class_embedding if name == "class_embedding"
                             else getattr(self.backbone, name))
                parameter.requires_grad_(True)
            else:
                module = getattr(self.backbone, name)
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            for name in self.trainable_layers:
                if name.startswith("layers."):
                    module = (self.backbone.transformer.resblocks[int(name.split(".")[1])] if self.is_clip
                              else self.backbone.encoder.layers[int(name.split(".")[1])])
                    module.train(True)
                elif name == "ln":
                    (self.backbone.ln_post if self.is_clip else self.backbone.encoder.ln).train(True)
                elif name in {"conv_proj", "conv1"}:
                    getattr(self.backbone, name).train(True)
        return self

    def _patch_positions(self, grid_height: int, grid_width: int) -> torch.Tensor:
        position = self.backbone.encoder.pos_embedding
        class_position, patch_position = position[:, :1], position[:, 1:]
        patch_position = patch_position.reshape(1, self.base_grid, self.base_grid, self.output_dim)
        patch_position = patch_position.permute(0, 3, 1, 2)
        if (grid_height, grid_width) != (self.base_grid, self.base_grid):
            patch_position = F.interpolate(patch_position, size=(grid_height, grid_width),
                                            mode="bicubic", align_corners=False)
        patch_position = patch_position.flatten(2).transpose(1, 2)
        return torch.cat([class_position, patch_position], dim=1)

    def _forward(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if self.is_clip:
            if self.clip_input_normalization == "imagenet":
                # Legacy/shared transform profile: invert ImageNet normalization, then apply CLIP stats.
                rgb = (images * self.imagenet_std.to(images.dtype) + self.imagenet_mean.to(images.dtype)).clamp(0, 1)
                images = (rgb - self.clip_mean.to(images.dtype)) / self.clip_std.to(images.dtype)
            # With the official OpenCLIP profile, tensors already have CLIP normalization.
            x = self.backbone.conv1(images)
            grid_height, grid_width = x.shape[-2:]
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            class_token = self.backbone.class_embedding.to(x.dtype).view(1, 1, -1)
            class_token = class_token.expand(x.shape[0], -1, -1)
            x = torch.cat([class_token, x], dim=1)
            positions = self.backbone.positional_embedding
            class_position, patch_position = positions[:1], positions[1:]
            patch_position = patch_position.reshape(1, self.base_grid, self.base_grid, self.output_dim).permute(0, 3, 1, 2)
            if (grid_height, grid_width) != (self.base_grid, self.base_grid):
                patch_position = F.interpolate(patch_position.float(), size=(grid_height, grid_width),
                                                mode="bicubic", align_corners=False).to(x.dtype)
            patch_position = patch_position.flatten(2).transpose(1, 2)
            position = torch.cat([class_position.view(1, 1, -1), patch_position], dim=1)
            x = self.backbone.ln_pre(x + position.to(x.dtype))
            x = self.backbone.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            x = self.backbone.ln_post(x)
            return x[:, 1:, :], (grid_height, grid_width)
        x = self.backbone.conv_proj(images)
        grid_height, grid_width = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        class_token = self.backbone.class_token.expand(images.shape[0], -1, -1)
        x = torch.cat([class_token, x], dim=1)
        x = x + self._patch_positions(grid_height, grid_width)
        x = self.backbone.encoder.dropout(x)
        for layer in self.backbone.encoder.layers:
            x = layer(x)
        x = self.backbone.encoder.ln(x)
        return x[:, 1:, :], (grid_height, grid_width)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if any(parameter.requires_grad for parameter in self.backbone.parameters()):
            return self._forward(images)
        with torch.no_grad():
            return self._forward(images)


class A3ViTTransformer(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, d_model: int = 512,
                 num_heads: int = 8, decoder_layers: int = 4,
                 feedforward_dim: int = 2048, max_length: int = 40,
                 dropout: float = 0.1, pretrained: bool = True,
                 backbone_name: str = "vit_b_16", pretrained_cache_dir: str | None = None,
                 clip_input_normalization: str = "imagenet"):
        super().__init__()
        self.encoder = ViTPatchEncoder(pretrained=pretrained, backbone_name=backbone_name,
                                       pretrained_cache_dir=pretrained_cache_dir,
                                       clip_input_normalization=clip_input_normalization)
        self.visual_projection = nn.Linear(self.encoder.output_dim, d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.decoder_position = nn.Parameter(torch.zeros(1, max_length, d_model))
        nn.init.trunc_normal_(self.decoder_position, std=0.02)
        self.decoder_dropout = nn.Dropout(dropout)
        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=d_model, nhead=num_heads,
                                       dim_feedforward=feedforward_dim, dropout=dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(decoder_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, vocab_size)
        self.d_model = d_model
        self.max_length = max_length

    def set_encoder_trainable_layers(self, layers=()) -> None:
        self.encoder.set_trainable_layers(layers)

    def encoder_parameters(self):
        return self.encoder.parameters()

    def decoder_parameters(self):
        return (parameter for name, parameter in self.named_parameters() if not name.startswith("encoder."))

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.encoder.train(True)
        return self

    def encode(self, images: torch.Tensor):
        patches, grid_shape = self.encoder(images)
        return self.visual_projection(patches), grid_shape

    def decode_prefix(self, memory: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        length = prefix.shape[1]
        if length > self.max_length:
            raise ValueError(f"Decoder prefix length {length} exceeds max_length={self.max_length}")
        target = self.embedding(prefix) * math.sqrt(self.d_model)
        target = self.decoder_dropout(target + self.decoder_position[:, :length])
        # For torch MultiheadAttention, boolean True entries are disallowed positions.
        causal_mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=prefix.device), diagonal=1)
        for layer in self.decoder_layers:
            target = layer(target, memory, tgt_mask=causal_mask)
        return self.classifier(self.decoder_norm(target))

    def forward(self, images: torch.Tensor, input_tokens: torch.Tensor) -> torch.Tensor:
        memory, _ = self.encode(images)
        return self.decode_prefix(memory, input_tokens)

    @torch.inference_mode()
    def generate_greedy(self, images: torch.Tensor, bos_id: int, eos_id: int,
                        max_length: int = 40):
        memory, _ = self.encode(images)
        batch = images.shape[0]
        prefix = torch.full((batch, 1), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=images.device)
        sequences = [[] for _ in range(batch)]
        for _ in range(max_length):
            logits = self.decode_prefix(memory, prefix)[:, -1]
            logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
            token = logits.argmax(dim=-1)
            for index, next_id in enumerate(token.tolist()):
                if not finished[index]:
                    sequences[index].append(next_id)
                    if next_id == eos_id:
                        finished[index] = True
            if finished.all():
                break
            prefix = torch.cat([prefix, token[:, None]], dim=1)
        return sequences

    @torch.inference_mode()
    def generate_beam(self, image: torch.Tensor, bos_id: int, eos_id: int,
                      beam_size: int = 3, max_length: int = 40,
                      length_penalty: float = 0.7) -> list[int]:
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.shape[0] != 1:
            raise ValueError("Beam search accepts exactly one image at a time")
        memory, _ = self.encode(image)
        beams = [([bos_id], 0.0, False)]

        def rank(item):
            length = max(1, len(item[0]) - 1)
            return item[1] / (((5.0 + length) / 6.0) ** length_penalty)

        for _ in range(max_length):
            candidates = []
            for sequence, score, ended in beams:
                if ended:
                    candidates.append((sequence, score, True))
                    continue
                prefix = torch.tensor([sequence], dtype=torch.long, device=image.device)
                logits = self.decode_prefix(memory, prefix)[0, -1]
                logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
                log_probs = torch.log_softmax(logits, dim=-1)
                values, indices = torch.topk(log_probs, k=min(beam_size, log_probs.numel()))
                for value, index in zip(values.tolist(), indices.tolist()):
                    candidates.append((sequence + [index], score + value, index == eos_id))
            beams = sorted(candidates, key=rank, reverse=True)[:beam_size]
            if all(item[2] for item in beams):
                break
        return max(beams, key=rank)[0][1:][:max_length]

    def generate_sample(self, images: torch.Tensor, bos_id: int, eos_id: int,
                        max_length: int = 40):
        """Categorical sampling with differentiable per-token log probabilities (SCST hook)."""
        memory, _ = self.encode(images)
        batch = images.shape[0]
        prefix = torch.full((batch, 1), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=images.device)
        sequences, log_probs = [[] for _ in range(batch)], []
        for _ in range(max_length):
            logits = self.decode_prefix(memory, prefix)[:, -1]
            logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
            distribution = torch.log_softmax(logits, dim=-1)
            token = torch.multinomial(distribution.exp(), num_samples=1).squeeze(1)
            selected_log_prob = distribution.gather(1, token[:, None]).squeeze(1)
            log_probs.append(selected_log_prob * (~finished))
            for index, next_id in enumerate(token.detach().tolist()):
                if not finished[index]:
                    sequences[index].append(next_id)
                    if next_id == eos_id:
                        finished[index] = True
            if finished.all():
                break
            prefix = torch.cat([prefix, token[:, None]], dim=1)
        return pack_sample(sequences, log_probs)
