"""A1: ImageNet ResNet-50 global visual feature + autoregressive GRU."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from foodlens.models.decoding import pack_sample, suppress_caption_special_tokens


class A1CNNGRU(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, embedding_dim: int = 512,
                 hidden_dim: int = 512, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.encoder = resnet50(weights=weights)
        self.encoder.fc = nn.Identity()  # 2048-d global average pooled representation
        self.image_to_hidden = nn.Linear(2048, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, vocab_size)
        self.hidden_dim = hidden_dim
        self.trainable_encoder_layers: tuple[str, ...] = ()
        self.set_encoder_trainable(())

    def set_encoder_trainable(self, layers=()) -> None:
        """Freeze the backbone, optionally unfreezing named ResNet stages (e.g. layer4)."""
        names = tuple(layers)
        valid = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4"}
        unknown = set(names) - valid
        if unknown:
            raise ValueError(f"Unknown ResNet stages: {sorted(unknown)}")
        self.trainable_encoder_layers = names
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        for name in names:
            for parameter in getattr(self.encoder, name).parameters():
                parameter.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            # Keep frozen BatchNorm statistics stable during decoder training.
            self.encoder.eval()
            for name in self.trainable_encoder_layers:
                getattr(self.encoder, name).train(True)
        return self

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        if any(parameter.requires_grad for parameter in self.encoder.parameters()):
            features = self.encoder(images)
        else:
            with torch.no_grad():
                features = self.encoder(images)
        return torch.tanh(self.image_to_hidden(features))

    def forward(self, images: torch.Tensor, input_tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits for each input prefix token."""
        hidden = self.encode(images).unsqueeze(0)
        embedded = self.dropout(self.embedding(input_tokens))
        states, _ = self.gru(embedded, hidden)
        return self.classifier(self.dropout(states))

    def _step(self, token: torch.Tensor, hidden: torch.Tensor):
        embedded = self.dropout(self.embedding(token))
        state, next_hidden = self.gru(embedded, hidden)
        return self.classifier(self.dropout(state[:, -1])), next_hidden

    @torch.inference_mode()
    def generate_greedy(self, images: torch.Tensor, bos_id: int, eos_id: int,
                        max_length: int = 40) -> list[list[int]]:
        hidden = self.encode(images).unsqueeze(0)
        batch = images.shape[0]
        token = torch.full((batch, 1), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=images.device)
        outputs = [[] for _ in range(batch)]
        for _ in range(max_length):
            logits, hidden = self._step(token, hidden)
            logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
            token = logits.argmax(dim=-1, keepdim=True)
            for index, next_id in enumerate(token.squeeze(1).tolist()):
                if not finished[index]:
                    outputs[index].append(next_id)
                    if next_id == eos_id:
                        finished[index] = True
            if finished.all():
                break
        return outputs

    @torch.inference_mode()
    def generate_beam(self, image: torch.Tensor, bos_id: int, eos_id: int,
                      beam_size: int = 3, max_length: int = 40,
                      length_penalty: float = 0.7) -> list[int]:
        """Single-image beam search; ranks cumulative log-probability with length penalty."""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.shape[0] != 1:
            raise ValueError("Beam search accepts exactly one image at a time")
        initial = self.encode(image).unsqueeze(0)
        # Each hypothesis stores [BOS,...], cumulative log probability, GRU state.
        beams = [([bos_id], 0.0, initial, False)]

        def rank(hypothesis):
            tokens, score, _, _ = hypothesis
            length = max(1, len(tokens) - 1)
            penalty = ((5.0 + length) / 6.0) ** length_penalty
            return score / penalty

        for _ in range(max_length):
            candidates = []
            for tokens, score, hidden, ended in beams:
                if ended:
                    candidates.append((tokens, score, hidden, True))
                    continue
                current = torch.tensor([[tokens[-1]]], dtype=torch.long, device=image.device)
                logits, next_hidden = self._step(current, hidden)
                logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
                log_probs = torch.log_softmax(logits[0], dim=-1)
                values, indices = torch.topk(log_probs, k=min(beam_size, log_probs.numel()))
                for value, index in zip(values.tolist(), indices.tolist()):
                    candidates.append((tokens + [index], score + value, next_hidden,
                                       index == eos_id))
            beams = sorted(candidates, key=rank, reverse=True)[:beam_size]
            if all(item[3] for item in beams):
                break
        best = max(beams, key=rank)[0][1:]
        return best[:max_length]

    def generate_sample(self, images: torch.Tensor, bos_id: int, eos_id: int,
                        max_length: int = 40) -> dict:
        """Sample tokens and preserve differentiable log probabilities for future SCST."""
        hidden = self.encode(images).unsqueeze(0)
        batch = images.shape[0]
        token = torch.full((batch, 1), bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=images.device)
        sequences, token_log_probs = [[] for _ in range(batch)], []
        for _ in range(max_length):
            logits, hidden = self._step(token, hidden)
            logits = suppress_caption_special_tokens(logits, self.embedding.padding_idx, bos_id)
            distribution = torch.log_softmax(logits, dim=-1)
            token = torch.multinomial(distribution.exp(), num_samples=1)
            selected = distribution.gather(1, token).squeeze(1)
            token_log_probs.append(selected * (~finished))
            for index, next_id in enumerate(token.squeeze(1).detach().tolist()):
                if not finished[index]:
                    sequences[index].append(next_id)
                    if next_id == eos_id:
                        finished[index] = True
            if finished.all():
                break
        return pack_sample(sequences, token_log_probs)
