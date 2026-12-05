"""Measure real-batch training throughput and peak CUDA memory on train images."""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import torch
import yaml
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


def benchmark(config_path: Path, batch_size: int, phase: str, warmup_steps: int, measure_steps: int,
              output_tag: str | None = None):
    config = load_config(config_path)
    seed_everything(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in
                                              ("paths", "data", "model", "training"))
    torch.hub.set_dir(str(paths["weights_cache_dir"]))
    vocab = Vocabulary.load(paths["processed_dir"] / "vocab.json")
    records = load_records_jsonl(paths["processed_dir"] / "train.jsonl")
    used_rows = records[:batch_size * (warmup_steps + measure_steps + 2)]
    dataset = CaptionTrainDataset(used_rows, paths["images_dir"], vocab,
                                  build_transforms(int(data_cfg["image_size"]))[0],
                                  int(data_cfg["max_caption_length"]))
    workers = int(data_cfg.get("num_workers", 0))
    loader_args = {"num_workers": workers, "pin_memory": device.type == "cuda",
                   "persistent_workers": workers > 0}
    if workers:
        loader_args["prefetch_factor"] = 2
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=partial(collate_train, pad_id=vocab.pad_id), **loader_args)

    model = build_caption_model(config, len(vocab.itos), vocab.pad_id).to(device)
    layers = model_cfg.get("unfreeze_layers", []) if phase == "partial_unfreeze" else []
    model.set_encoder_trainable_layers(layers)
    model.train()
    optimizer = make_optimizer(model, config)
    amp_name = str(train_cfg["amp_dtype"]).casefold()
    amp_dtype = torch.float16 if amp_name == "float16" else torch.bfloat16
    amp_enabled = bool(train_cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, reduction="sum",
                                    label_smoothing=float(train_cfg.get("label_smoothing", 0.0)))
    iterator = iter(loader)
    observations = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    oom_error = None
    try:
        for step in range(warmup_steps + measure_steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            try:
                images, tokens, _ = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                images, tokens, _ = next(iterator)
            images, tokens = images.to(device, non_blocking=True), tokens.to(device, non_blocking=True)
            inputs, targets = tokens[:, :-1], tokens[:, 1:]
            valid_tokens = int(targets.ne(vocab.pad_id).sum())
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_enabled, amp_dtype):
                logits = model(images, inputs)
                loss_sum = criterion(logits.reshape(-1, len(vocab.itos)), targets.reshape(-1))
                loss = loss_sum / max(1, valid_tokens)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            if step >= warmup_steps:
                observations.append({"seconds": elapsed, "images": int(images.shape[0]),
                                     "tokens": valid_tokens, "loss": float(loss.detach())})
    except torch.cuda.OutOfMemoryError as exc:
        oom_error = str(exc).splitlines()[0]
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_seconds = sum(row["seconds"] for row in observations)
    report = {"status": "oom" if oom_error else "ok", "oom_error": oom_error,
              "model": model_cfg["name"], "config": str(config_path),
              "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory
              if device.type == "cuda" else None,
              "image_size": int(data_cfg["image_size"]), "phase": phase,
              "unfreeze_layers": layers, "batch_size": batch_size,
              "warmup_steps": warmup_steps, "measured_steps": len(observations),
              "mean_step_seconds": total_seconds / max(1, len(observations)),
              "images_per_second": sum(row["images"] for row in observations) / max(1e-12, total_seconds),
              "target_tokens_per_second": sum(row["tokens"] for row in observations) / max(1e-12, total_seconds),
              "mean_token_ce": sum(row["loss"] for row in observations) / max(1, len(observations)),
              "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9
              if device.type == "cuda" else None,
              "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9
              if device.type == "cuda" else None,
              "observations": observations}
    tag = output_tag or f"{model_cfg['name']}_{phase}_bs{batch_size}"
    output = PROJECT / "outputs/benchmarks" / f"{tag}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--phase", choices=("frozen", "partial_unfreeze"), default="frozen")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measure-steps", type=int, default=8)
    parser.add_argument("--output-tag", help="optional unique benchmark filename to avoid overwriting prior profiles")
    args = parser.parse_args()
    benchmark(args.config, args.batch_size, args.phase, args.warmup_steps, args.measure_steps,
              args.output_tag)


if __name__ == "__main__":
    main()
