"""Fixed-batch decoder overfit check for A2 or A3 (training split only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from foodlens.datasets.food500_cap import CaptionTrainDataset, collate_train
from foodlens.datasets.transforms import build_transforms
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary
from foodlens.training.train_a1 import (_autocast, load_config, load_records_jsonl,
                                        seed_everything)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, data_cfg, train_cfg = config["paths"], config["data"], config["training"]
    torch.hub.set_dir(str(paths["weights_cache_dir"]))
    vocab = Vocabulary.load(paths["processed_dir"] / "vocab.json")
    records = load_records_jsonl(paths["processed_dir"] / "train.jsonl")[:args.samples]
    transform = build_transforms(int(data_cfg["image_size"]))[1]
    dataset = CaptionTrainDataset(records, paths["images_dir"], vocab, transform,
                                  int(data_cfg["max_caption_length"]))
    images, captions, _ = next(iter(DataLoader(dataset, batch_size=len(dataset), shuffle=False,
                                               collate_fn=lambda rows: collate_train(rows, vocab.pad_id))))
    images, captions = images.to(device), captions.to(device)
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id).to(device)
    model.set_encoder_trainable_layers(())
    optimizer = torch.optim.AdamW(list(model.decoder_parameters()), lr=1e-3, weight_decay=0.0)
    amp_name = str(train_cfg["amp_dtype"]).casefold()
    amp_dtype = torch.float16 if amp_name == "float16" else torch.bfloat16
    amp_enabled = bool(train_cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    targets = captions[:, 1:]

    @torch.inference_mode()
    def measure():
        model.eval()
        with _autocast(device, amp_enabled, amp_dtype):
            logits = model(images, captions[:, :-1])
            return float(F.cross_entropy(logits.reshape(-1, len(vocab.itos)), targets.reshape(-1),
                                         ignore_index=vocab.pad_id))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    initial = measure()
    curve = [{"step": 0, "fixed_batch_token_ce": initial}]
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp_enabled, amp_dtype):
            logits = model(images, captions[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, len(vocab.itos)), targets.reshape(-1),
                                   ignore_index=vocab.pad_id)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 4 == 0 or step == args.steps:
            value = measure()
            curve.append({"step": step, "fixed_batch_token_ce": value})
            print(json.dumps(curve[-1]), flush=True)
            model.train()
    final = measure()
    report = {"model": config["model"]["name"], "config": str(args.config),
              "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "samples": len(dataset), "steps": args.steps,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                           if parameter.requires_grad),
              "initial_fixed_batch_token_ce": initial, "final_fixed_batch_token_ce": final,
              "decreased": final < initial, "curve": curve,
              "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9
              if device.type == "cuda" else None,
              "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9
              if device.type == "cuda" else None}
    output = paths["output_dir"] / "overfit_small.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["decreased"]:
        raise SystemExit("Fixed-batch overfit check did not reduce token CE")


if __name__ == "__main__":
    main()
