"""A2: ResNet grid features, visual self-attention, additive attention and GRU."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from foodlens.models.decoding import pack_sample, suppress_caption_special_tokens


class ResNetGridEncoder(nn.Module):
    output_dim = 2048
    VALID_STAGES = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"}

    def __init__(self, pretrained: bool = True, backbone_name: str = "resnet50"):
        super().__init__()
        if backbone_name not in {"resnet50", "resnet101"}:
            raise ValueError(f"Unsupported A2 backbone: {backbone_name}; choose resnet50 or resnet101")
        self.backbone_name = backbone_name
        weights = models.get_model_weights(backbone_name).DEFAULT if pretrained else None
        self.backbone = models.get_model(backbone_name, weights=weights)
        self.backbone.fc = nn.Identity()
        self.trainable_layers: tuple[str, ...] = ()
        self.set_trainable_layers(())

    def set_trainable_layers(self, layers=()) -> None:
        layers = tuple(layers)
        unknown = set(layers) - self.VALID_STAGES
        if unknown:
            raise ValueError(f"Unknown ResNet stages: {sorted(unknown)}")
        self.trainable_layers = layers
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        for name in layers:
            for parameter in getattr(self.backbone, name).parameters():
                parameter.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            for name in self.trainable_layers:
                getattr(self.backbone, name).train(True)
        return self

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if any(parameter.requires_grad for parameter in self.backbone.parameters()):
            feature_map = self._grid_map(images)
        else:
            with torch.no_grad():
                feature_map = self._grid_map(images)
        batch, channels, height, width = feature_map.shape
        return feature_map.flatten(2).transpose(1, 2), (height, width)

    def _grid_map(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        return self.backbone.layer4(x)


class A2CNNGridAttentionGRU(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, embedding_dim: int = 512,
                 hidden_dim: int = 512, attention_dim: int = 512, num_heads: int = 8,
                 dropout: float = 0.3, pretrained: bool = True,
                 backbone_name: str = "resnet50"):
        super().__init__()
        self.encoder = ResNetGridEncoder(pretrained=pretrained, backbone_name=backbone_name)
        self.visual_projection = nn.Linear(self.encoder.output_dim, hidden_dim)
        self.visual_position = nn.Parameter(torch.zeros(1, hidden_dim, 7, 7))
        nn.init.trunc_normal_(self.visual_position, std=0.02)
        self.visual_norm1 = nn.LayerNorm(hidden_dim)
        self.visual_self_attention = nn.MultiheadAttention(hidden_dim, num_heads,
                                                           dropout=dropout, batch_first=True)
        self.visual_norm2 = nn.LayerNorm(hidden_dim)
        self.visual_ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim * 4, hidden_dim))
        self.visual_dropout = nn.Dropout(dropout)

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.attention_key = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.attention_query = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.attention_score = nn.Linear(attention_dim, 1, bias=False)
        self.initial_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.gru_cell = nn.GRUCell(embedding_dim + hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, vocab_size)
        self.hidden_dim = hidden_dim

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
        grid, grid_shape = self.encoder(images)
        batch, cells, _ = grid.shape
        height, width = grid_shape
        position = F.interpolate(self.visual_position, size=(height, width), mode="bicubic",
                                 align_corners=False).flatten(2).transpose(1, 2)
        features = self.visual_projection(grid) + position.expand(batch, -1, -1)
        normalized = self.visual_norm1(features)
        attended, _ = self.visual_self_attention(normalized, normalized, normalized,
                                                   need_weights=False)
        features = features + self.visual_dropout(attended)
        features = features + self.visual_dropout(self.visual_ffn(self.visual_norm2(features)))
        hidden = torch.tanh(self.initial_hidden(features.mean(dim=1)))
        keys = self.attention_key(features)
        return features, keys, hidden, grid_shape

    def _attend(self, features: torch.Tensor, keys: torch.Tensor, hidden: torch.Tensor):
        query = self.attention_query(hidden).unsqueeze(1)
        scores = self.attention_score(torch.tanh(keys + query)).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), features).squeeze(1)
        return context, weights

    def _step(self, token: torch.Tensor, hidden: torch.Tensor,
              features: torch.Tensor, keys: torch.Tensor):
        context, weights = self._attend(features, keys, hidden)
        embedded = self.dropout(self.embedding(token.reshape(-1)))
        hidden = self.gru_cell(torch.cat([embedded, context], dim=-1), hidden)
        logits = self.classifier(self.dropout(hidden))
        return logits, hidden, weights

    def forward(self, images: torch.Tensor, input_tokens: torch.Tensor,
                return_attention: bool = False):
        features, keys, hidden, _ = self.encode(images)
        logits, attentions = [], []
        for position in range(input_tokens.shape[1]):
            step_logits, hidden, weights = self._step(input_tokens[:, position], hidden, features, keys)
            logits.append(step_logits)
            attentions.append(weights)
        output = torch.stack(logits, dim=1)
        if return_attention:
            return output, torch.stack(attentions, dim=1)
        return output

    @torch.inference_mode()
    def generate_greedy(self, images: torch.Tensor, bos_id: int, eos_id: int,
                        max_length: int = 40, return_attention: bool = False):
        features, keys, hidden, grid_shape = self.encode(images)
        batch = images.shape[0]
        token = torch.full((batch,), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=images.device)
        sequences, attentions = [[] for _ in range(batch)], []
        for _ in range(max_length):
            logits, hidden, weights = self._step(token, hidden, features, keys)
            logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
            token = logits.argmax(dim=-1)
            attentions.append(weights * (~finished).unsqueeze(-1))
            for index, next_id in enumerate(token.tolist()):
                if not finished[index]:
                    sequences[index].append(next_id)
                    if next_id == eos_id:
                        finished[index] = True
            if finished.all():
                break
        if return_attention:
            attention = torch.stack(attentions, dim=1)
            return sequences, attention.reshape(batch, -1, *grid_shape)
        return sequences

    @torch.inference_mode()
    def generate_beam(self, image: torch.Tensor, bos_id: int, eos_id: int,
                      beam_size: int = 3, max_length: int = 40,
                      length_penalty: float = 0.7) -> list[int]:
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.shape[0] != 1:
            raise ValueError("Beam search accepts exactly one image at a time")
        features, keys, initial_hidden, _ = self.encode(image)
        beams = [([bos_id], 0.0, initial_hidden, False)]

        def rank(item):
            length = max(1, len(item[0]) - 1)
            return item[1] / (((5.0 + length) / 6.0) ** length_penalty)

        for _ in range(max_length):
            candidates = []
            for sequence, score, hidden, ended in beams:
                if ended:
                    candidates.append((sequence, score, hidden, True))
                    continue
                token = torch.tensor([sequence[-1]], dtype=torch.long, device=image.device)
                logits, next_hidden, _ = self._step(token, hidden, features, keys)
                logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
                log_probs = torch.log_softmax(logits[0], dim=-1)
                values, indices = torch.topk(log_probs, k=min(beam_size, log_probs.numel()))
                for value, index in zip(values.tolist(), indices.tolist()):
                    candidates.append((sequence + [index], score + value, next_hidden, index == eos_id))
            beams = sorted(candidates, key=rank, reverse=True)[:beam_size]
            if all(item[3] for item in beams):
                break
        return max(beams, key=rank)[0][1:][:max_length]

    def generate_sample(self, images: torch.Tensor, bos_id: int, eos_id: int,
                        max_length: int = 40):
        """Categorical sampling with differentiable per-token log probabilities (SCST hook)."""
        features, keys, hidden, _ = self.encode(images)
        batch = images.shape[0]
        token = torch.full((batch,), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=images.device)
        sequences, log_probs = [[] for _ in range(batch)], []
        for _ in range(max_length):
            logits, hidden, _ = self._step(token, hidden, features, keys)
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
        return pack_sample(sequences, log_probs)
