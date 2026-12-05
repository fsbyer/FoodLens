"""Small shared helpers for future policy-gradient caption sampling."""
from __future__ import annotations

import torch


def suppress_caption_special_tokens(logits: torch.Tensor, pad_id: int, bos_id: int) -> torch.Tensor:
    """Prevent PAD/BOS from being emitted as content during autoregressive decoding."""
    logits = logits.clone()
    logits[..., int(pad_id)] = -torch.inf
    logits[..., int(bos_id)] = -torch.inf
    return logits


def pack_sample(sequences: list[list[int]], token_log_probs: list[torch.Tensor]) -> dict:
    """Return sampled token IDs and differentiable token/sequence log probabilities."""
    log_probs = torch.stack(token_log_probs, dim=1)
    lengths = torch.tensor([len(sequence) for sequence in sequences], device=log_probs.device)
    mask = torch.arange(log_probs.shape[1], device=log_probs.device)[None, :] < lengths[:, None]
    return {"token_ids": sequences, "token_log_probs": log_probs,
            "sequence_log_probs": (log_probs * mask).sum(dim=1), "token_mask": mask}
