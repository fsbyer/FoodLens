"""Train B4 ViT ingredient and nutrition multi-task predictor."""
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
from torch.utils.data import DataLoader
from tqdm import tqdm

from foodlens.datasets.nutrition5k import Nutrition5kDataset, build_ingredient_vocab, collate_nutrition, load_split
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.training.nutrition_objectives import (B4TargetStats, b4_multitask_loss,
                                                    b4_prediction_to_json,
                                                    build_b4_class_pos_weight,
                                                    build_b4_joint_mass_stats,
                                                    build_b4_positive_mass_weight)
from foodlens.training.train_a1 import _autocast, load_config, pick_device, seed_everything


def _save_checkpoint(path, model, optimizer, scheduler, scaler, config, stats, epoch,
                     best_val_loss, global_step, decision_threshold=0.5,
                     validation_metrics=None, best_validation_metrics=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "config": config, "target_stats": stats.to_dict(), "epoch": epoch,
                "best_val_total_loss": best_val_loss, "global_step": global_step,
                "decision_threshold": decision_threshold,
                "validation_metrics": validation_metrics,
                "best_validation_metrics": best_validation_metrics,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}, path)


@torch.inference_mode()
def _evaluate(model, loader, records, stats, device, amp_enabled, amp_dtype, config, output_dir,
              class_pos_weight=None, joint_mass_stats=None):
    model.eval()
    loss_sum = sample_count = 0
    component_sums = {}
    output_rows, reference_rows = [], []
    weights = config["training"]
    for batch in tqdm(loader, desc="B4 validation", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        with _autocast(device, amp_enabled, amp_dtype):
            outputs = model(images)
        losses = b4_multitask_loss(outputs, batch, stats,
                                  lambda_cls=float(weights["lambda_cls"]),
                                  lambda_item=float(weights["lambda_item"]),
                                  lambda_dish=float(weights["lambda_dish"]),
                                  class_pos_weight=class_pos_weight,
                                  positive_mass_weight=weights.get("positive_mass_weight_stats"),
                                  lambda_joint_mass=float(weights.get("lambda_joint_mass", 0.0)),
                                  joint_mass_stats=joint_mass_stats,
                                  joint_mass_delta=float(weights.get("joint_mass_delta", 1.0)))
        count = images.shape[0]
        loss_sum += float(losses["total"]) * count
        for key, value in losses.items():
            component_sums[key] = component_sums.get(key, 0.0) + float(value) * count
        sample_count += count
        for index in range(count):
            output_rows.append({key: outputs[key][index:index + 1].detach().cpu() for key in
                                ("ingredient_logits", "item_mass_normalized", "dish_nutrition_normalized")})
        reference_rows.extend(records[len(reference_rows):len(reference_rows) + count])
    candidates = tuple(float(value) for value in weights.get(
        "ingredient_threshold_candidates", (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)))
    if not candidates or any(not 0.0 < value < 1.0 for value in candidates):
        raise ValueError("ingredient_threshold_candidates must contain values between zero and one")
    scored = []
    for threshold in candidates:
        predictions = [b4_prediction_to_json(output, stats, threshold=threshold) for output in output_rows]
        serialized = [json.dumps(prediction, ensure_ascii=False, separators=(",", ":"))
                      for prediction in predictions]
        parsed = [json.loads(value) for value in serialized]
        metrics = evaluate_nutrition_predictions(parsed, reference_rows)
        scored.append((metrics["ingredient_f1"], -abs(threshold - 0.5), threshold,
                       metrics, parsed, serialized))
    _, _, selected_threshold, metrics, predictions, serialized = max(
        scored, key=lambda result: (result[0], result[1]))
    metrics["val_total_loss"] = loss_sum / max(1, sample_count)
    for key, value in component_sums.items():
        if key != "total":
            metrics[f"val_{key}_loss"] = value / max(1, sample_count)
    metrics["ingredient_threshold"] = selected_threshold
    metrics.update(compute_structured_text_metrics(predictions, reference_rows, serialized))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "val_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row, prediction, prediction_json in zip(reference_rows, predictions, serialized):
            stream.write(json.dumps({"dish_id": row["dish_id"], "image": row["image"],
                                     "prediction": prediction, "prediction_json": prediction_json,
                                     "target": row["target"]},
                                    ensure_ascii=False) + "\n")
    return metrics


def train(args):
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = pick_device(config["device"])
    paths, data_cfg, model_cfg, train_cfg = (config[name] for name in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")
    val_records = load_split(paths["annotations_dir"], "val")
    ingredient_vocab = build_ingredient_vocab(train_records)
    vocab_payload = json.loads(paths["ingredient_vocab"].read_text(encoding="utf-8"))
    if vocab_payload.get("source_split") != "train" or vocab_payload.get("to_id") != ingredient_vocab:
        raise ValueError("Saved B4 vocabulary does not match the teacher train split")
    stats = B4TargetStats.load(paths["target_stats"])
    if tuple(name for name, _ in sorted(ingredient_vocab.items(), key=lambda pair: pair[1])) != stats.ingredient_names:
        raise ValueError("B4 normalization statistics and ingredient vocabulary order differ")
    if train_cfg.get("max_train_samples"):
        train_records = train_records[:int(train_cfg["max_train_samples"])]
    if train_cfg.get("max_val_samples"):
        val_records = val_records[:int(train_cfg["max_val_samples"])]
    classification_loss = str(train_cfg.get("classification_loss", "bce"))
    if classification_loss not in {"bce", "bce_pos_weight"}:
        raise ValueError("training.classification_loss must be 'bce' or 'bce_pos_weight'")
    class_pos_weight = None
    if classification_loss == "bce_pos_weight":
        class_pos_weight = build_b4_class_pos_weight(
            train_records, ingredient_vocab,
            exponent=float(train_cfg.get("class_pos_weight_exponent", 0.5)),
            maximum=float(train_cfg.get("class_pos_weight_max", 5.0)),
            smoothing=float(train_cfg.get("class_pos_weight_smoothing", 1.0)),
            normalize_mean=bool(train_cfg.get("class_pos_weight_normalize_mean", True)))
        config["training"]["class_pos_weight_values"] = class_pos_weight.tolist()
    mass_weight_settings = train_cfg.get("positive_mass_weight", {})
    positive_mass_weight = None
    if mass_weight_settings.get("enabled", False):
        if classification_loss != "bce_pos_weight":
            raise ValueError("positive_mass_weight requires classification_loss='bce_pos_weight'")
        positive_mass_weight = build_b4_positive_mass_weight(
            train_records, ingredient_vocab,
            exponent=float(mass_weight_settings.get("exponent", 0.5)),
            minimum=float(mass_weight_settings.get("minimum", 0.5)),
            maximum=float(mass_weight_settings.get("maximum", 2.0)))
        config["training"]["positive_mass_weight_stats"] = positive_mass_weight
    lambda_joint_mass = float(train_cfg.get("lambda_joint_mass", 0.0))
    joint_mass_stats = None
    if lambda_joint_mass:
        joint_cfg = train_cfg.get("joint_mass", {})
        joint_mass_stats = build_b4_joint_mass_stats(
            train_records, ingredient_vocab,
            max_mass_multiplier=float(joint_cfg.get("max_mass_multiplier", 2.0)))
        config["training"]["joint_mass_stats"] = joint_mass_stats
    train_transform, eval_transform = build_transforms(int(data_cfg["image_size"]))
    train_dataset = Nutrition5kDataset(train_records, paths["image_root"], ingredient_vocab, train_transform)
    val_dataset = Nutrition5kDataset(val_records, paths["image_root"], ingredient_vocab, eval_transform)
    worker_count = int(data_cfg["num_workers"])
    loader_options = {"num_workers": worker_count, "pin_memory": device.type == "cuda",
                      "persistent_workers": worker_count > 0}
    if worker_count:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, batch_size=int(train_cfg["batch_size"]), shuffle=True,
                              collate_fn=collate_nutrition, **loader_options)
    val_loader = DataLoader(val_dataset, batch_size=min(16, int(train_cfg["batch_size"])), shuffle=False,
                            collate_fn=collate_nutrition, **loader_options)
    torch.hub.set_dir(str(paths["weights_cache_dir"]))
    model = B4NutritionNet(len(ingredient_vocab), backbone_name=str(model_cfg["backbone_name"]),
                           dropout=float(model_cfg["dropout"]), pretrained=bool(model_cfg["pretrained"]),
                           unfreeze_layers=model_cfg.get("unfreeze_layers", ())).to(device)
    optimizer = torch.optim.AdamW([
        {"params": list(model.encoder_parameters()), "lr": float(train_cfg["encoder_lr"]), "name": "encoder"},
        {"params": list(model.head_parameters()), "lr": float(train_cfg["head_lr"]), "name": "heads"},
    ], weight_decay=float(train_cfg["weight_decay"]))
    epochs, accumulation = int(train_cfg["epochs"]), int(train_cfg["grad_accum_steps"])
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_updates = max(1, epochs * updates_per_epoch)
    warmup_updates = int(train_cfg["warmup_epochs"]) * updates_per_epoch
    def scale(step):
        if warmup_updates and step < warmup_updates:
            return max(1e-3, (step + 1) / warmup_updates)
        progress = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    amp_dtype = torch.bfloat16 if str(train_cfg["amp_dtype"]).lower() == "bfloat16" else torch.float16
    amp_enabled = bool(train_cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and amp_dtype == torch.float16)
    start_epoch, global_step, best_val_loss = 0, 0, float("inf")
    best_val_metrics = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"]); scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, global_step = int(checkpoint["epoch"]), int(checkpoint["global_step"])
        best_val_loss = float(checkpoint["best_val_total_loss"])
        best_val_metrics = checkpoint.get("best_validation_metrics")
        rng = checkpoint["rng"]
        random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch"])
        if device.type == "cuda" and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
    output_dir, checkpoint_dir = paths["output_dir"], paths["checkpoint_dir"]
    output_dir.mkdir(parents=True, exist_ok=True); checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if class_pos_weight is not None:
        (output_dir / "class_pos_weight.json").write_text(
            json.dumps({"source_split": "train", "ingredient_order": list(stats.ingredient_names),
                        "weights": class_pos_weight.tolist(),
                        "min": float(class_pos_weight.min()), "max": float(class_pos_weight.max()),
                        "mean": float(class_pos_weight.mean()),
                        "positive_images": len(train_records),
                        "exponent": float(train_cfg.get("class_pos_weight_exponent", 0.5)),
                        "maximum": float(train_cfg.get("class_pos_weight_max", 5.0)),
                        "smoothing": float(train_cfg.get("class_pos_weight_smoothing", 1.0)),
                        "normalize_mean": bool(train_cfg.get("class_pos_weight_normalize_mean", True)),
                        "formula": "clamp(sqrt((negative+smoothing)/(positive+smoothing)), 1, maximum)"},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if positive_mass_weight is not None:
        (output_dir / "positive_mass_weight.json").write_text(
            json.dumps(positive_mass_weight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    history_path = output_dir / "history.jsonl"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    patience = int(train_cfg.get("early_stopping_patience", 0))
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    epochs_without_improvement = 0
    for epoch in range(start_epoch, epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        layers = tuple(model_cfg.get("unfreeze_layers", ())) if epoch >= int(train_cfg["freeze_encoder_epochs"]) else ()
        model.set_encoder_trainable_layers(layers); model.train()
        running_keys = ["total", "ingredient", "item_mass", "dish"]
        if lambda_joint_mass:
            running_keys.extend(("joint_mass", "joint_mass_positive", "joint_mass_negative"))
        running = {key: 0.0 for key in running_keys}
        samples_seen = 0
        iterator = iter(train_loader)
        progress = tqdm(range(updates_per_epoch), desc=f"B4 epoch {epoch + 1}/{epochs}")
        for _ in progress:
            window = []
            for _micro in range(accumulation):
                try:
                    window.append(next(iterator))
                except StopIteration:
                    break
            window_samples = sum(batch["image"].shape[0] for batch in window)
            optimizer.zero_grad(set_to_none=True)
            for batch in window:
                images = batch["image"].to(device, non_blocking=True)
                with _autocast(device, amp_enabled, amp_dtype):
                    outputs = model(images)
                    losses = b4_multitask_loss(outputs, batch, stats,
                                              lambda_cls=float(train_cfg["lambda_cls"]),
                                              lambda_item=float(train_cfg["lambda_item"]),
                                              lambda_dish=float(train_cfg["lambda_dish"]),
                                              class_pos_weight=class_pos_weight,
                                              positive_mass_weight=positive_mass_weight,
                                              lambda_joint_mass=lambda_joint_mass,
                                              joint_mass_stats=joint_mass_stats,
                                              joint_mass_delta=float(train_cfg.get("joint_mass_delta", 1.0)))
                    if not torch.isfinite(losses["total"]):
                        raise FloatingPointError(f"Non-finite B4 loss at epoch {epoch + 1}")
                    loss = losses["total"] * batch["image"].shape[0] / max(1, window_samples)
                scaler.scale(loss).backward()
                for key in running:
                    running[key] += float(losses[key].detach()) * batch["image"].shape[0]
                samples_seen += batch["image"].shape[0]
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip_norm"]))
            scaler.step(optimizer); scaler.update(); scheduler.step(); global_step += 1
            progress.set_postfix(loss=f"{running['total'] / max(1, samples_seen):.3f}")
        val_metrics = _evaluate(model, val_loader, val_records, stats, device, amp_enabled, amp_dtype,
                                config, output_dir / "predictions" / run_id / f"epoch_{epoch + 1:03d}",
                                class_pos_weight=class_pos_weight, joint_mass_stats=joint_mass_stats)
        checkpoint_improved = val_metrics["val_total_loss"] < best_val_loss
        early_stopping_improved = val_metrics["val_total_loss"] < best_val_loss - min_delta
        row = {"run_id": run_id, "model": "b4_vit_multitask", "epoch": epoch + 1,
               "global_step": global_step, "train_total_loss": running["total"] / max(1, samples_seen),
               "train_ingredient_loss": running["ingredient"] / max(1, samples_seen),
               "train_item_mass_loss": running["item_mass"] / max(1, samples_seen),
               "train_dish_loss": running["dish"] / max(1, samples_seen),
               "train_joint_mass_loss": running.get("joint_mass", 0.0) / max(1, samples_seen),
               "train_joint_mass_positive_loss": running.get("joint_mass_positive", 0.0) / max(1, samples_seen),
               "train_joint_mass_negative_loss": running.get("joint_mass_negative", 0.0) / max(1, samples_seen),
               "lambda_joint_mass": lambda_joint_mass,
               "joint_mass_median_g": joint_mass_stats["positive_mass_median_g"] if joint_mass_stats else None,
               "joint_mass_prediction_cap_g": joint_mass_stats["prediction_cap_g"] if joint_mass_stats else None,
               "classification_loss": classification_loss,
               "class_pos_weight_mean": float(class_pos_weight.mean()) if class_pos_weight is not None else None,
               "class_pos_weight_min": float(class_pos_weight.min()) if class_pos_weight is not None else None,
               "class_pos_weight_max": float(class_pos_weight.max()) if class_pos_weight is not None else None,
               "positive_mass_weight_enabled": positive_mass_weight is not None,
               "positive_mass_reference_g": positive_mass_weight["reference_mass_g"] if positive_mass_weight else None,
               "positive_mass_normalization": positive_mass_weight["normalization"] if positive_mass_weight else None,
               "encoder_trainable_layers": layers,
               "selection_metric": "val_total_loss", "selected_checkpoint": checkpoint_improved,
               "epoch_seconds": time.perf_counter() - started,
               "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
               "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else None,
               **val_metrics}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False))
        _save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, scheduler, scaler,
                         config, stats, epoch + 1, min(best_val_loss, val_metrics["val_total_loss"]), global_step,
                         val_metrics["ingredient_threshold"], val_metrics,
                         val_metrics if checkpoint_improved else (best_val_metrics or val_metrics))
        if checkpoint_improved:
            best_val_loss = val_metrics["val_total_loss"]
            best_val_metrics = val_metrics
            _save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, scheduler, scaler,
                             config, stats, epoch + 1, best_val_loss, global_step,
                             val_metrics["ingredient_threshold"], val_metrics, best_val_metrics)
        if early_stopping_improved:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if patience and epochs_without_improvement >= patience:
            print(f"Early stopping after {epoch + 1} epochs: val_total_loss did not improve for {patience} epochs")
            break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/b4_nutrition5k_student.yaml"))
    parser.add_argument("--resume", type=Path)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
