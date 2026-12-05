"""Shared teacher-forced trainer for A2/A3 on the exact A1 data/evaluation protocol."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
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

from foodlens.datasets.food500_cap import (CaptionEvalDataset, CaptionTrainDataset,
                                           collate_eval, collate_train)
from foodlens.datasets.transforms import build_transforms
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary
from foodlens.training.train_a1 import (_autocast, configure_java, evaluate, load_config,
                                        load_records_jsonl, pick_device, save_checkpoint,
                                        seed_everything)


def make_optimizer(model, config):
    encoder = list(model.encoder_parameters())
    decoder = list(model.decoder_parameters())
    if not encoder or not decoder:
        raise ValueError("A2/A3 require separate visual-encoder and decoder parameter groups")
    return torch.optim.AdamW([
        {"params": encoder, "lr": float(config["training"]["encoder_lr"]), "name": "encoder"},
        {"params": decoder, "lr": float(config["training"]["decoder_lr"]), "name": "decoder"},
    ], weight_decay=float(config["training"]["weight_decay"]))


def train(args):
    config = load_config(args.config)
    configure_java(config.get("evaluation", {}).get("java_home"))
    seed_everything(int(config["seed"]))
    device = pick_device(config["device"])
    data_cfg, model_cfg, train_cfg, paths = (config[key] for key in ("data", "model", "training", "paths"))
    torch.hub.set_dir(str(paths["weights_cache_dir"]))
    vocab = Vocabulary.load(paths["processed_dir"] / "vocab.json")
    train_records = load_records_jsonl(paths["processed_dir"] / "train.jsonl")
    val_records = load_records_jsonl(paths["processed_dir"] / "val.jsonl")
    train_transform, eval_transform = build_transforms(
        int(data_cfg["image_size"]), profile=str(data_cfg.get("transform_profile", "shared")))
    train_dataset = CaptionTrainDataset(train_records, paths["images_dir"], vocab, train_transform,
                                        int(data_cfg["max_caption_length"]))
    val_dataset = CaptionEvalDataset(val_records, paths["images_dir"], eval_transform)
    if train_cfg.get("max_train_samples"):
        train_dataset.records = train_dataset.records[:int(train_cfg["max_train_samples"])]
    if train_cfg.get("max_val_samples"):
        val_dataset.items = val_dataset.items[:int(train_cfg["max_val_samples"])]

    worker_count = int(data_cfg["num_workers"])
    loader_workers = {"num_workers": worker_count, "pin_memory": device.type == "cuda",
                      "persistent_workers": worker_count > 0}
    if worker_count > 0:
        loader_workers["prefetch_factor"] = 2
    generator = torch.Generator().manual_seed(int(config["seed"]))
    train_loader = DataLoader(train_dataset, batch_size=int(train_cfg["batch_size"]), shuffle=True,
                              collate_fn=partial(collate_train, pad_id=vocab.pad_id), generator=generator,
                              **loader_workers)
    val_loader = DataLoader(val_dataset, batch_size=min(8, int(train_cfg["batch_size"])), shuffle=False,
                            collate_fn=collate_eval, **loader_workers)

    model = build_caption_model(config, len(vocab.itos), vocab.pad_id).to(device)
    optimizer = make_optimizer(model, config)
    amp_name = str(train_cfg["amp_dtype"]).casefold()
    amp_dtype = torch.float16 if amp_name == "float16" else torch.bfloat16
    amp_enabled = bool(train_cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    epochs = int(args.epochs or train_cfg["epochs"])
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
        rng = checkpoint.get("rng_state")
        if rng:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if device.type == "cuda" and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        start_epoch = int(checkpoint["epoch"])
        best_cider = float(checkpoint["best_cider_d"])
        global_step = int(checkpoint["global_step"])
    else:
        start_epoch, best_cider, global_step = 0, float("-inf"), 0

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(json.dumps({"model": model_cfg["name"], "device": str(device),
                      "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      "gpu_memory_gb": round(torch.cuda.get_device_properties(device).total_memory / 1e9, 2)
                      if device.type == "cuda" else None,
                      "train_pairs": len(train_dataset), "validation_images": len(val_dataset),
                      "vocab_size": len(vocab.itos), "parameters": total_parameters,
                      "trainable_parameters_initial": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "batch_size": train_cfg["batch_size"], "grad_accum_steps": accumulation,
                      "amp": amp_enabled, "image_size": data_cfg["image_size"]}, indent=2))

    run_id = time.strftime("%Y%m%d_%H%M%S")
    stop = False
    for epoch in range(start_epoch, epochs):
        epoch_started = time.perf_counter()
        generator.manual_seed(int(config["seed"]) + epoch)
        epoch_start_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        trainable_layers = model_cfg.get("unfreeze_layers", []) if epoch >= int(train_cfg["freeze_encoder_epochs"]) else []
        model.set_encoder_trainable_layers(trainable_layers)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        running_loss, token_count, update_count = 0.0, 0, 0
        iterator, batches = iter(train_loader), len(train_loader)
        progress = tqdm(range(0, batches, accumulation), desc=f"{model_cfg['name']} epoch {epoch + 1}/{epochs}")
        for _ in progress:
            window = []
            for _microbatch in range(accumulation):
                try:
                    window.append(next(iterator))
                except StopIteration:
                    break
            valid_tokens = sum(int((tokens[:, 1:] != vocab.pad_id).sum()) for _, tokens, _ in window)
            optimizer.zero_grad(set_to_none=True)
            for images, tokens, _names in window:
                images = images.to(device, non_blocking=True)
                tokens = tokens.to(device, non_blocking=True)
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
            progress.set_postfix(loss=f"{running_loss / max(1, token_count):.3f}")
            if args.max_steps and update_count >= args.max_steps:
                stop = True
                break

        val_scores, _ = evaluate(model, val_loader, vocab, device, amp_enabled, amp_dtype,
                                 int(data_cfg["max_caption_length"]),
                                 output_dir / "predictions" / run_id / f"epoch_{epoch + 1:03d}")
        row = {"run_id": run_id, "model": model_cfg["name"], "epoch": epoch + 1,
               "global_step": global_step, "train_token_ce": running_loss / max(1, token_count),
               "encoder_trainable_layers": trainable_layers, "learning_rates_start": epoch_start_lrs,
               "learning_rates_next": [float(group["lr"]) for group in optimizer.param_groups],
               "epoch_seconds": time.perf_counter() - epoch_started,
               "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
               "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else None,
               **val_scores}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False))
        save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, vocab, config, epoch + 1,
                        max(best_cider, val_scores["CIDEr-D"]), global_step, scheduler, scaler)
        if val_scores["CIDEr-D"] > best_cider:
            best_cider = val_scores["CIDEr-D"]
            save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, vocab, config, epoch + 1,
                            best_cider, global_step, scheduler, scaler)
        if stop:
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-steps", type=int, help="limit optimizer steps for a small integration run")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
