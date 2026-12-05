"""Train A1 with teacher forcing, token-normalized CE and configurable accumulation/AMP."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.food500_cap import (CaptionEvalDataset, CaptionTrainDataset, collate_eval,
                                           collate_train, load_records)
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.caption_metrics import compute_caption_metrics, configure_java
from foodlens.models.a1_cnn_gru import A1CNNGRU
from foodlens.tokenizer import Vocabulary


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, value in config["paths"].items():
        config["paths"][name] = (PROJECT / value).resolve()
    return config


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch environment")
    return device


def _autocast(device: torch.device, enabled: bool, dtype: torch.dtype):
    if device.type != "cuda" or not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def save_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


@torch.inference_mode()
def evaluate(model, loader, vocab, device, amp_enabled, amp_dtype, max_length, epoch_dir=None):
    model.eval()
    references, hypotheses, predictions = {}, {}, []
    for images, captions, filenames in tqdm(loader, desc="validation", leave=False):
        images = images.to(device, non_blocking=True)
        with _autocast(device, amp_enabled, amp_dtype):
            token_ids = model.generate_greedy(images, vocab.bos_id, vocab.eos_id, max_length)
        for filename, refs, ids in zip(filenames, captions, token_ids):
            image_id = filename
            prediction = vocab.decode(ids)
            references[image_id] = refs
            hypotheses[image_id] = prediction
            predictions.append({"filename": filename, "references": refs, "prediction": prediction})
    scores = compute_caption_metrics(references, hypotheses)
    if epoch_dir is not None:
        save_jsonl(epoch_dir / "val_predictions.jsonl", predictions)
    return scores, predictions


def make_optimizer(model, config):
    return torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters()], "lr": config["training"]["encoder_lr"], "name": "encoder"},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.")],
         "lr": config["training"]["decoder_lr"], "name": "decoder"},
    ], weight_decay=config["training"]["weight_decay"])


def save_checkpoint(path, model, optimizer, vocab, config, epoch, best_cider, global_step,
                    scheduler=None, scaler=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "vocab_tokens": vocab.itos, "config": config, "epoch": epoch,
                "best_cider_d": best_cider, "global_step": global_step,
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "scaler": scaler.state_dict() if scaler is not None else None,
                "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                              "torch": torch.get_rng_state(),
                              "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                "torch_version": torch.__version__, "python_version": sys.version,
                "cuda_version": torch.version.cuda, "seed": config["seed"]}, path)


def train(args):
    config = load_config(args.config)
    configure_java(config.get("evaluation", {}).get("java_home"))
    seed_everything(int(config["seed"]))
    device = pick_device(config["device"])
    data_cfg, model_cfg, train_cfg, paths = (config[k] for k in ("data", "model", "training", "paths"))
    torch.hub.set_dir(str(paths["weights_cache_dir"]))
    processed = paths["processed_dir"]
    vocab = Vocabulary.load(processed / "vocab.json")
    train_records = load_records_jsonl(processed / "train.jsonl")
    val_records = load_records_jsonl(processed / "val.jsonl")
    train_transform, eval_transform = build_transforms(int(data_cfg["image_size"]))
    train_dataset = CaptionTrainDataset(train_records, paths["images_dir"], vocab, train_transform,
                                        int(data_cfg["max_caption_length"]))
    val_dataset = CaptionEvalDataset(val_records, paths["images_dir"], eval_transform)
    if train_cfg.get("max_train_samples"):
        train_dataset.records = train_dataset.records[:int(train_cfg["max_train_samples"])]
    if train_cfg.get("max_val_samples"):
        val_dataset.items = val_dataset.items[:int(train_cfg["max_val_samples"])]
    generator = torch.Generator().manual_seed(int(config["seed"]))
    worker_count = int(data_cfg["num_workers"])
    loader_workers = {"num_workers": worker_count, "pin_memory": device.type == "cuda",
                      "persistent_workers": worker_count > 0}
    if worker_count > 0:
        loader_workers["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, batch_size=int(train_cfg["batch_size"]), shuffle=True,
                              collate_fn=partial(collate_train, pad_id=vocab.pad_id), generator=generator,
                              **loader_workers)
    val_loader = DataLoader(val_dataset, batch_size=min(16, int(train_cfg["batch_size"])), shuffle=False,
                            collate_fn=collate_eval, **loader_workers)

    model = A1CNNGRU(len(vocab.itos), vocab.pad_id, int(model_cfg["embedding_dim"]),
                     int(model_cfg["hidden_dim"]), float(model_cfg["dropout"]), bool(model_cfg["pretrained"]))
    model.to(device)
    optimizer = make_optimizer(model, config)
    amp_name = train_cfg["amp_dtype"].casefold()
    amp_dtype = torch.float16 if amp_name == "float16" else torch.bfloat16
    amp_enabled = bool(train_cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    epochs = int(args.epochs or train_cfg["epochs"])
    run_id = time.strftime("%Y%m%d_%H%M%S")
    accumulation = int(train_cfg["grad_accum_steps"])
    updates_per_epoch = (len(train_loader) + accumulation - 1) // accumulation
    total_updates = max(1, epochs * updates_per_epoch)
    warmup_updates = max(0, int(train_cfg["warmup_epochs"]) * updates_per_epoch)
    def lr_scale(step):
        if warmup_updates and step < warmup_updates:
            return max(1e-3, (step + 1) / warmup_updates)
        progress = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, reduction="sum",
                                    label_smoothing=float(train_cfg["label_smoothing"]))
    output_dir, checkpoint_dir = paths["output_dir"], paths["checkpoint_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.jsonl"
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scheduler"):
            scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        rng_state = checkpoint.get("rng_state")
        if rng_state:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"])
            if device.type == "cuda" and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        start_epoch = int(checkpoint["epoch"])
        best_cider = float(checkpoint["best_cider_d"])
        global_step = int(checkpoint["global_step"])
    else:
        start_epoch, best_cider, global_step = 0, float("-inf"), 0

    print(json.dumps({"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      "gpu_memory_gb": round(torch.cuda.get_device_properties(device).total_memory / 1e9, 2)
                      if device.type == "cuda" else None, "train_pairs": len(train_dataset),
                      "validation_images": len(val_dataset), "vocab_size": len(vocab.itos),
                      "batch_size": train_cfg["batch_size"], "grad_accum_steps": train_cfg["grad_accum_steps"],
                      "amp": amp_enabled}, indent=2))

    stop = False
    for epoch in range(start_epoch, epochs):
        generator.manual_seed(int(config["seed"]) + epoch)
        epoch_start_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        trainable = model_cfg["unfreeze_layers"] if epoch >= int(train_cfg["freeze_encoder_epochs"]) else []
        model.set_encoder_trainable(trainable)
        model.train()
        running_loss, token_count, update_count = 0.0, 0, 0
        iterator = iter(train_loader)
        num_batches = len(train_loader)
        progress = tqdm(range(0, num_batches, int(train_cfg["grad_accum_steps"])), desc=f"epoch {epoch + 1}/{epochs}")
        for window_start in progress:
            window = []
            for _ in range(int(train_cfg["grad_accum_steps"])):
                try:
                    window.append(next(iterator))
                except StopIteration:
                    break
            valid_tokens = sum(int((tokens[:, 1:] != vocab.pad_id).sum()) for _, tokens, _ in window)
            optimizer.zero_grad(set_to_none=True)
            for images, tokens, _ in window:
                images, tokens = images.to(device, non_blocking=True), tokens.to(device, non_blocking=True)
                inputs, targets = tokens[:, :-1], tokens[:, 1:]
                with _autocast(device, amp_enabled, amp_dtype):
                    logits = model(images, inputs)
                    loss_sum = criterion(logits.reshape(-1, len(vocab.itos)), targets.reshape(-1))
                    loss = loss_sum / max(1, valid_tokens)
                scaler.scale(loss).backward()
                running_loss += float(loss_sum.detach())
                token_count += int((targets != vocab.pad_id).sum())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            update_count += 1
            if args.max_steps and update_count >= args.max_steps:
                stop = True
                break
            progress.set_postfix(loss=f"{running_loss / max(1, token_count):.3f}")

        scores, predictions = evaluate(model, val_loader, vocab, device, amp_enabled, amp_dtype,
                                       int(data_cfg["max_caption_length"]),
                                       output_dir / "predictions" / run_id / f"epoch_{epoch + 1:03d}")
        row = {"run_id": run_id, "epoch": epoch + 1, "global_step": global_step,
               "train_token_ce": running_loss / max(1, token_count),
               "encoder_trainable_layers": trainable, "learning_rates_start": epoch_start_lrs,
               "learning_rates_next": [float(group["lr"]) for group in optimizer.param_groups],
               **scores}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False))
        save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, vocab, config, epoch + 1,
                        max(best_cider, scores["CIDEr-D"]), global_step, scheduler, scaler)
        if scores["CIDEr-D"] > best_cider:
            best_cider = scores["CIDEr-D"]
            save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, vocab, config, epoch + 1,
                            best_cider, global_step, scheduler, scaler)
        if stop:
            break


def load_records_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/a1_food500.yaml")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-steps", type=int, help="limit optimizer updates for smoke tests")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
