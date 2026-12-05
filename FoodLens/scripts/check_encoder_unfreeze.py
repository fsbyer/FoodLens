"""Run one real minibatch with configured partial encoder unfreezing."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from foodlens.datasets.food500_cap import CaptionTrainDataset, collate_train
from foodlens.datasets.transforms import build_transforms
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary
from foodlens.training.train_a1 import (_autocast, load_config, load_records_jsonl,
                                        seed_everything)
from foodlens.training.train_caption import make_optimizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-caption-tokens", type=int, default=8)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in
                                              ("paths", "data", "model", "training"))
    torch.hub.set_dir(str(paths["weights_cache_dir"]))
    vocab = Vocabulary.load(paths["processed_dir"] / "vocab.json")
    rows = load_records_jsonl(paths["processed_dir"] / "train.jsonl")[:1]
    dataset = CaptionTrainDataset(rows, paths["images_dir"], vocab,
                                  build_transforms(int(data_cfg["image_size"]))[1],
                                  int(data_cfg["max_caption_length"]))
    images, tokens, _ = next(iter(DataLoader(
        dataset, batch_size=1, collate_fn=lambda batch: collate_train(batch, vocab.pad_id))))
    images, tokens = images.to(device), tokens.to(device)
    token_limit = max(2, min(tokens.shape[1], args.max_caption_tokens))
    tokens = tokens[:, :token_limit]
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id).to(device)
    layers = model_cfg.get("unfreeze_layers", [])
    model.set_encoder_trainable_layers(layers)
    if not layers:
        raise ValueError("This check requires at least one configured encoder layer to unfreeze")
    optimizer = make_optimizer(model, config)
    amp_name = str(train_cfg["amp_dtype"]).casefold()
    amp_dtype = torch.float16 if amp_name == "float16" else torch.bfloat16
    amp_enabled = bool(train_cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _autocast(device, amp_enabled, amp_dtype):
        logits = model(images, tokens[:, :-1])
        loss = nn.functional.cross_entropy(logits.reshape(-1, len(vocab.itos)), tokens[:, 1:].reshape(-1),
                                            ignore_index=vocab.pad_id)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
    encoder_grad_params = [name for name, parameter in model.named_parameters()
                           if name.startswith("encoder.") and parameter.requires_grad and parameter.grad is not None]
    if not encoder_grad_params:
        raise RuntimeError(f"No configured encoder layer received gradients: {layers}")
    scaler.step(optimizer)
    scaler.update()
    report = {"model": model_cfg["name"], "config": str(args.config), "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "image_size": int(data_cfg["image_size"]), "sample_count": 1,
              "caption_tokens": token_limit, "unfreeze_layers": layers,
              "encoder_parameters_with_grad": len(encoder_grad_params),
              "example_gradient_parameter": encoder_grad_params[0], "loss": float(loss.detach()),
              "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9
              if device.type == "cuda" else None,
              "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9
              if device.type == "cuda" else None}
    output = paths["output_dir"] / "encoder_unfreeze_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
