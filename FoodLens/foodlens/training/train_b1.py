"""Train B1 structured Nutrition JSON with the A3 ViT/Transformer architecture."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from foodlens.datasets.nutrition5k import load_split
from foodlens.datasets.nutrition_json import (NutritionJsonDataset, NutritionJsonTokenizer,
                                               collate_nutrition_json)
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions, strict_json_loads
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from foodlens.models.b1_structured_json import B1StructuredJsonGenerator, load_a3_compatible_weights
from foodlens.training.train_a1 import _autocast, load_config, pick_device, seed_everything


def _save_checkpoint(path, model, optimizer, scheduler, scaler, config, epoch, best_val_loss,
                     global_step, validation_metrics=None, best_validation_metrics=None,
                     scheduler_spec=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "config": config, "epoch": epoch, "best_val_token_ce": best_val_loss,
                "validation_metrics": validation_metrics,
                "best_validation_metrics": best_validation_metrics,
                "scheduler_spec": scheduler_spec,
                "global_step": global_step, "rng": {"python": random.getstate(),
                "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}, path)


@torch.inference_mode()
def _evaluate(model, loader, tokenizer, records, device, amp_enabled, amp_dtype, max_length, output_dir):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, reduction="sum")
    loss_sum = token_count = 0
    predictions = []
    record_by_id = {row["dish_id"]: row for row in records}
    for batch in tqdm(loader, desc="B1 validation", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        decoder_input = batch["decoder_input_ids"].to(device, non_blocking=True)
        targets = batch["target_ids"].to(device, non_blocking=True)
        with _autocast(device, amp_enabled, amp_dtype):
            logits = model(images, decoder_input)
        loss_sum += float(criterion(logits.float().reshape(-1, len(tokenizer.tokens)), targets.reshape(-1)))
        token_count += int((targets != tokenizer.pad_id).sum())
        with _autocast(device, amp_enabled, amp_dtype):
            sequences = model.generate_greedy(images, tokenizer.bos_id, tokenizer.eos_id, max_length)
        for dish_id, image_path, sequence in zip(batch["dish_id"], batch["image_path"], sequences):
            text = tokenizer.decode(sequence)
            try:
                parsed = strict_json_loads(text)
            except (json.JSONDecodeError, TypeError, ValueError):
                parsed = None
            target_row = record_by_id[dish_id]
            predictions.append({"dish_id": dish_id, "image": image_path, "prediction_text": text,
                                "prediction": parsed, "target": target_row["target"]})
    scores = evaluate_nutrition_predictions([row["prediction"] for row in predictions], records)
    scores.update(compute_structured_text_metrics(
        [row["prediction"] for row in predictions], records,
        [row["prediction_text"] for row in predictions]))
    scores["val_token_ce"] = loss_sum / max(1, token_count)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "val_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return scores


def train(args):
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = pick_device(config["device"])
    paths, data_cfg, model_cfg, train_cfg = (config[name] for name in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")
    val_records = load_split(paths["annotations_dir"], "val")
    if train_cfg.get("max_train_samples"):
        train_records = train_records[:int(train_cfg["max_train_samples"])]
    if train_cfg.get("max_val_samples"):
        val_records = val_records[:int(train_cfg["max_val_samples"])]
    tokenizer = NutritionJsonTokenizer.load(paths["tokenizer"])
    train_transform, eval_transform = build_transforms(int(data_cfg["image_size"]))
    train_dataset = NutritionJsonDataset(train_records, paths["image_root"], tokenizer, train_transform)
    val_dataset = NutritionJsonDataset(val_records, paths["image_root"], tokenizer, eval_transform)
    max_length = int(data_cfg["max_sequence_length"])
    collate = partial(collate_nutrition_json, pad_id=tokenizer.pad_id, max_length=max_length)
    worker_count = int(data_cfg["num_workers"])
    loader_options = {"num_workers": worker_count, "pin_memory": device.type == "cuda",
                      "persistent_workers": worker_count > 0}
    if worker_count:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, batch_size=int(train_cfg["batch_size"]), shuffle=True,
                              collate_fn=collate, **loader_options)
    val_loader = DataLoader(val_dataset, batch_size=min(4, int(train_cfg["batch_size"])), shuffle=False,
                            collate_fn=collate, **loader_options)
    torch.hub.set_dir(str(paths.get("weights_cache_dir", Path("data/cache/torch"))))
    model = B1StructuredJsonGenerator(
        len(tokenizer.tokens), tokenizer.pad_id, d_model=int(model_cfg["d_model"]),
        num_heads=int(model_cfg["num_heads"]), decoder_layers=int(model_cfg["decoder_layers"]),
        feedforward_dim=int(model_cfg["feedforward_dim"]), max_length=max_length,
        dropout=float(model_cfg["dropout"]), pretrained=bool(model_cfg["pretrained"]),
        backbone_name=str(model_cfg["backbone_name"])).to(device)
    transfer_report = None
    a3_checkpoint = paths.get("a3_init_checkpoint")
    if a3_checkpoint is not None and a3_checkpoint.is_file():
        transfer_report = load_a3_compatible_weights(model, a3_checkpoint)
    (paths["output_dir"] / "initialization").mkdir(parents=True, exist_ok=True)
    (paths["output_dir"] / "initialization" / "a3_weight_transfer.json").write_text(
        json.dumps(transfer_report or {"loaded_key_count": 0, "reason": "A3 best checkpoint not present"},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    optimizer = torch.optim.AdamW([
        {"params": list(model.encoder_parameters()), "lr": float(train_cfg["encoder_lr"]), "name": "encoder"},
        {"params": list(model.decoder_parameters()), "lr": float(train_cfg["decoder_lr"]), "name": "decoder"},
    ], weight_decay=float(train_cfg["weight_decay"]))
    epochs, accumulation = int(train_cfg["epochs"]), int(train_cfg["grad_accum_steps"])
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_updates = max(1, epochs * updates_per_epoch)
    warmup_updates = int(train_cfg["warmup_epochs"]) * updates_per_epoch
    schedule_start_step, schedule_duration_updates = 0, total_updates
    schedule_warmup_updates = warmup_updates
    schedule_mode = "warmup_cosine"
    def scale(step):
        phase_step = max(0, step - schedule_start_step)
        if schedule_warmup_updates and phase_step < schedule_warmup_updates:
            return max(1e-3, (phase_step + 1) / schedule_warmup_updates)
        progress = (phase_step - schedule_warmup_updates) / max(
            1, schedule_duration_updates - schedule_warmup_updates)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    configured_base_lrs = list(scheduler.base_lrs)
    amp_dtype = torch.bfloat16 if str(train_cfg["amp_dtype"]).lower() == "bfloat16" else torch.float16
    amp_enabled = bool(train_cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    start_epoch, global_step, best_val_loss = 0, 0, float("inf")
    best_val_metrics = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, global_step = int(checkpoint["epoch"]), int(checkpoint["global_step"])
        best_val_loss = float(checkpoint["best_val_token_ce"])
        best_val_metrics = checkpoint.get("best_validation_metrics")
        current_metrics = checkpoint.get("validation_metrics")
        if current_metrics and abs(float(current_metrics.get("val_token_ce", float("inf"))) - best_val_loss) < 1e-12:
            best_val_metrics = current_metrics
        previous_epochs = int(checkpoint.get("config", {}).get("training", {}).get("epochs", epochs))
        saved_schedule = checkpoint.get("scheduler_spec")
        if saved_schedule:
            schedule_start_step = int(saved_schedule["start_step"])
            schedule_duration_updates = int(saved_schedule["duration_updates"])
            schedule_warmup_updates = int(saved_schedule["warmup_updates"])
            schedule_mode = str(saved_schedule["mode"])
            scheduler.load_state_dict(checkpoint["scheduler"])
        elif epochs > previous_epochs:
            # The original cosine reached zero at epoch 15. Rebase a fresh low-rate cosine
            # over the remaining epochs instead of loading the exhausted 15-epoch schedule.
            schedule_start_step = global_step
            schedule_duration_updates = max(1, (epochs - start_epoch) * updates_per_epoch)
            schedule_warmup_updates = int(train_cfg.get("resume_warmup_epochs", 0)) * updates_per_epoch
            schedule_mode = "rebased_cosine_extension"
            scheduler.base_lrs = configured_base_lrs
            scheduler.last_epoch = global_step
            scheduler._step_count = global_step + 1
            resumed_lrs = [base_lr * scale(global_step) for base_lr in configured_base_lrs]
            for group, base_lr, learning_rate in zip(optimizer.param_groups, configured_base_lrs, resumed_lrs):
                group["initial_lr"] = base_lr
                group["lr"] = learning_rate
            scheduler._last_lr = resumed_lrs
        else:
            scheduler.load_state_dict(checkpoint["scheduler"])
        rng = checkpoint["rng"]
        random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch"])
        if device.type == "cuda" and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
    output_dir, checkpoint_dir = paths["output_dir"], paths["checkpoint_dir"]
    output_dir.mkdir(parents=True, exist_ok=True); checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.jsonl"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, reduction="sum")
    patience = int(train_cfg.get("early_stopping_patience", 0))
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    schedule_spec = {"mode": schedule_mode, "start_step": schedule_start_step,
                     "duration_updates": schedule_duration_updates,
                     "warmup_updates": schedule_warmup_updates}
    initial_best_path = checkpoint_dir / "best.pt"
    if args.resume and not initial_best_path.exists():
        _save_checkpoint(initial_best_path, model, optimizer, scheduler, scaler, config,
                         start_epoch, best_val_loss, global_step, best_val_metrics,
                         best_val_metrics, schedule_spec)
    epochs_without_improvement = 0
    for epoch in range(start_epoch, epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        layers = tuple(model_cfg.get("unfreeze_layers", ())) if epoch >= int(train_cfg["freeze_encoder_epochs"]) else ()
        model.set_encoder_trainable_layers(layers)
        model.train()
        total_loss = token_count = 0
        iterator = iter(train_loader)
        progress = tqdm(range(updates_per_epoch), desc=f"B1 epoch {epoch + 1}/{epochs}")
        for _ in progress:
            window = []
            for _micro in range(accumulation):
                try:
                    window.append(next(iterator))
                except StopIteration:
                    break
            valid_count = sum(int((batch["target_ids"] != tokenizer.pad_id).sum()) for batch in window)
            optimizer.zero_grad(set_to_none=True)
            for batch in window:
                images = batch["image"].to(device, non_blocking=True)
                inputs = batch["decoder_input_ids"].to(device, non_blocking=True)
                targets = batch["target_ids"].to(device, non_blocking=True)
                with _autocast(device, amp_enabled, amp_dtype):
                    logits = model(images, inputs)
                    loss_sum = criterion(logits.float().reshape(-1, len(tokenizer.tokens)), targets.reshape(-1))
                    loss = loss_sum / max(1, valid_count)
                scaler.scale(loss).backward()
                total_loss += float(loss_sum.detach()); token_count += int((targets != tokenizer.pad_id).sum())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
            scaler.step(optimizer); scaler.update(); scheduler.step(); global_step += 1
            progress.set_postfix(token_ce=f"{total_loss / max(1, token_count):.3f}")
        val_scores = _evaluate(model, val_loader, tokenizer, val_records, device, amp_enabled,
                               amp_dtype, max_length, output_dir / "predictions" / run_id / f"epoch_{epoch + 1:03d}")
        checkpoint_improved = val_scores["val_token_ce"] < best_val_loss
        early_stopping_improved = val_scores["val_token_ce"] < best_val_loss - min_delta
        row = {"run_id": run_id, "model": "b1_structured_json", "epoch": epoch + 1,
               "global_step": global_step, "train_token_ce": total_loss / max(1, token_count),
               "encoder_trainable_layers": layers, "epoch_seconds": time.perf_counter() - started,
               "schedule_mode": schedule_mode,
               "encoder_lr": next(group["lr"] for group in optimizer.param_groups if group["name"] == "encoder"),
               "decoder_lr": next(group["lr"] for group in optimizer.param_groups if group["name"] == "decoder"),
               "selection_metric": "val_token_ce", "selected_checkpoint": checkpoint_improved,
               "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
               "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else None,
               **val_scores}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False))
        _save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, scheduler, scaler,
                         config, epoch + 1, min(best_val_loss, val_scores["val_token_ce"]), global_step,
                         val_scores, val_scores if checkpoint_improved else (best_val_metrics or val_scores),
                         schedule_spec)
        if checkpoint_improved:
            best_val_loss = val_scores["val_token_ce"]
            best_val_metrics = val_scores
            _save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, scheduler, scaler,
                             config, epoch + 1, best_val_loss, global_step, val_scores, best_val_metrics,
                             schedule_spec)
        if early_stopping_improved:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if patience and epochs_without_improvement >= patience:
            print(f"Early stopping after {epoch + 1} epochs: val_token_ce did not improve for {patience} epochs")
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/b1_nutrition5k_student.yaml"))
    parser.add_argument("--resume", type=Path)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
