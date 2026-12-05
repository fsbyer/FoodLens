"""Validation-only B4 threshold scan and per-ingredient loss attribution."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import (NUTRITION_FIELDS, Nutrition5kDataset, build_ingredient_vocab,
                                            collate_nutrition, load_split)
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.training.nutrition_objectives import B4TargetStats, b4_prediction_to_json


def _huber(errors: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    absolute = errors.abs()
    return torch.where(absolute <= delta, 0.5 * errors.square(), delta * (absolute - 0.5 * delta))


def _frequency_group_metrics(predictions, records, train_counts):
    bins = (("rare_lt5", 0, 5), ("low_5_19", 5, 20),
            ("medium_20_99", 20, 100), ("frequent_ge100", 100, None))
    classes = {name for name, count in train_counts.items() if count > 0}
    groups = {}
    for group, lower, upper in bins:
        names = {name for name in classes if count_in_range(train_counts[name], lower, upper)}
        groups[group] = _score_group(predictions, records, names, len(names), lower, upper)
    unknown_targets = {item["name"] for row in records for item in row["target"]["items"]} - classes
    if unknown_targets:
        groups["unseen_from_train"] = _score_group(predictions, records, unknown_targets,
                                                   len(unknown_targets), None, None)
    return groups


def count_in_range(value, lower, upper):
    return value >= lower and (upper is None or value < upper)


def _score_group(predictions, records, group_names, class_count, lower, upper):
    tp = fp = fn = 0
    mass_errors = []
    positive_pairs = 0
    for prediction, row in zip(predictions, records):
        pred_weights = {}
        for item in prediction.get("items", []):
            if item["name"] in group_names:
                pred_weights[item["name"]] = pred_weights.get(item["name"], 0.0) + float(item["weight_g"])
        target_weights = {}
        for item in row["target"]["items"]:
            if item["name"] in group_names:
                target_weights[item["name"]] = target_weights.get(item["name"], 0.0) + float(item["weight_g"])
        pred_names, target_names = set(pred_weights), set(target_weights)
        tp += len(pred_names & target_names)
        fp += len(pred_names - target_names)
        fn += len(target_names - pred_names)
        positive_pairs += len(target_names)
        for name in pred_names | target_names:
            mass_errors.append(abs(pred_weights.get(name, 0.0) - target_weights.get(name, 0.0)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"train_frequency_range": [lower, upper], "ingredient_classes": class_count,
            "val_positive_items": positive_pairs, "precision_micro": precision,
            "recall_micro": recall, "f1_micro": f1, "weight_pairs_union": len(mass_errors),
            "item_weight_mae_g": sum(mass_errors) / max(1, len(mass_errors)),
            "item_weight_mse_g2": sum(value * value for value in mass_errors) /
                                  max(1, len(mass_errors))}


@torch.inference_mode()
def run(args):
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")
    val_records = load_split(paths["annotations_dir"], "val")
    vocab = build_ingredient_vocab(train_records)
    stats = B4TargetStats.from_dict(checkpoint["target_stats"])
    names = tuple(name for name, _ in sorted(vocab.items(), key=lambda pair: pair[1]))
    if names != stats.ingredient_names:
        raise ValueError("Train ingredient vocabulary differs from checkpoint target statistics")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, eval_transform = build_transforms(int(data_cfg["image_size"]))
    dataset = Nutrition5kDataset(val_records, paths["image_root"], vocab, eval_transform)
    loader = DataLoader(dataset, batch_size=min(8, int(train_cfg["batch_size"])), shuffle=False,
                        num_workers=int(data_cfg.get("num_workers", 0)),
                        pin_memory=device.type == "cuda", collate_fn=collate_nutrition)
    model = B4NutritionNet(len(vocab), backbone_name=str(model_cfg["backbone_name"]),
                           dropout=float(model_cfg["dropout"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    train_counts = Counter(name for row in train_records
                           for name in {item["name"] for item in row["target"]["items"]})
    logits_rows, normalized_mass_rows, dish_rows, presence_rows, grams_rows = [], [], [], [], []
    batch_sizes = []
    for batch in tqdm(loader, desc=f"B4 val diagnostics: {args.label}"):
        outputs = model(batch["image"].to(device, non_blocking=True))
        logits_rows.append(outputs["ingredient_logits"].float().cpu())
        normalized_mass_rows.append(outputs["item_mass_normalized"].float().cpu())
        dish_rows.append(outputs["dish_nutrition_normalized"].float().cpu())
        presence_rows.append(batch["ingredient_targets"].float().cpu())
        grams_rows.append(batch["item_weights_g"].float().cpu())
        batch_sizes.append(int(batch["image"].shape[0]))
    logits = torch.cat(logits_rows)
    predicted_mass = torch.cat(normalized_mass_rows)
    dish_predictions = torch.cat(dish_rows)
    presence = torch.cat(presence_rows)
    grams = torch.cat(grams_rows)

    mean = torch.tensor(stats.item_log_mean).float()
    std = torch.tensor(stats.item_log_std).float()
    target_normalized = (torch.log1p(grams.clamp_min(0)) - mean) / std
    losses = _huber(predicted_mass - target_normalized) * presence
    class_counts = presence.sum(dim=0)
    class_positive_loss_sum = losses.sum(dim=0)
    class_mean = class_positive_loss_sum / class_counts.clamp_min(1)
    class_loss_sum = torch.zeros_like(class_positive_loss_sum)
    offset = 0
    for batch_size in batch_sizes:
        batch_slice = slice(offset, offset + batch_size)
        denominator = max(1.0, float(presence[batch_slice].sum()))
        class_loss_sum += losses[batch_slice].sum(dim=0) * (batch_size / len(val_records)) / denominator
        offset += batch_size
    total_item_loss = float(class_loss_sum.sum())
    dish_target = (torch.log1p(torch.stack([torch.tensor(
        [float(row["target"][field]) for field in NUTRITION_FIELDS], dtype=torch.float32)
        for row in val_records], dim=0).clamp_min(0)) -
        torch.tensor(stats.dish_log_mean).float()) / torch.tensor(stats.dish_log_std).float()
    dish_losses = _huber(dish_predictions - dish_target).mean(dim=1)
    config_pos_weight = checkpoint.get("config", {}).get("training", {}).get(
        "class_pos_weight_values")
    pos_weight_tensor = torch.tensor(config_pos_weight, dtype=torch.float32) if config_pos_weight else None
    cls_losses = F.binary_cross_entropy_with_logits(logits.float(), presence.float(),
                                                     pos_weight=pos_weight_tensor, reduction="mean")
    val_dish_loss = float(dish_losses.mean())
    val_total_loss = (float(train_cfg["lambda_cls"]) * float(cls_losses) +
                      float(train_cfg["lambda_item"]) * total_item_loss +
                      float(train_cfg["lambda_dish"]) * val_dish_loss)
    attribution = []
    for index, name in enumerate(names):
        n_train = int(train_counts.get(name, 0))
        n_val = int(class_counts[index])
        contribution = float(class_loss_sum[index])
        attribution.append({"ingredient": name, "train_occurrences": n_train,
                            "val_positive_images": n_val,
                            "item_log_std": float(stats.item_log_std[index]),
                            "mean_normalized_huber": float(class_mean[index]) if n_val else None,
                            "val_item_loss_contribution": contribution,
                            "share_of_val_item_loss": contribution / total_item_loss if total_item_loss else 0.0})
    attribution.sort(key=lambda row: row["val_item_loss_contribution"], reverse=True)
    rare_groups = {}
    for limit in (2, 5, 10):
        selected = [row for row in attribution if row["train_occurrences"] < limit]
        rare_groups[f"train_occurrences_lt_{limit}"] = {
            "ingredient_classes": len(selected),
            "val_positive_pairs": sum(row["val_positive_images"] for row in selected),
            "share_of_val_item_loss": sum(row["val_item_loss_contribution"] for row in selected) /
                                      total_item_loss if total_item_loss else 0.0,
        }

    targets = [{"dish_id": row["dish_id"], "target": row["target"]} for row in val_records]
    candidate_thresholds = [round(0.05 + 0.025 * index, 3) for index in range(35)]
    curve = []
    chosen = None
    for threshold in candidate_thresholds:
        predictions = [b4_prediction_to_json({"ingredient_logits": logits[i],
                                               "item_mass_normalized": predicted_mass[i],
                                               "dish_nutrition_normalized": dish_predictions[i]},
                                              stats, threshold=threshold)
                       for i in range(len(val_records))]
        curve_metrics = evaluate_nutrition_predictions(predictions, targets)
        curve.append({"threshold": threshold, "ingredient_precision": curve_metrics["ingredient_precision"],
                      "ingredient_recall": curve_metrics["ingredient_recall"],
                      "ingredient_f1": curve_metrics["ingredient_f1"]})
        candidate = (curve_metrics["ingredient_f1"], -abs(threshold - 0.5), threshold)
        if chosen is None or candidate > chosen:
            chosen = candidate
    selected_threshold = chosen[2]

    predictions = [b4_prediction_to_json({"ingredient_logits": logits[i],
                                           "item_mass_normalized": predicted_mass[i],
                                           "dish_nutrition_normalized": dish_predictions[i]},
                                          stats, threshold=selected_threshold)
                   for i in range(len(val_records))]
    serialized = [json.dumps(prediction, ensure_ascii=False, separators=(",", ":"))
                  for prediction in predictions]
    metrics = evaluate_nutrition_predictions(predictions, targets)
    metrics.update(compute_structured_text_metrics(predictions, targets, serialized))
    metrics["ingredient_threshold"] = selected_threshold

    out_dir = args.output_dir.resolve() / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "val_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row, prediction, text in zip(val_records, predictions, serialized):
            stream.write(json.dumps({"dish_id": row["dish_id"], "image": row["image"],
                                     "prediction": prediction, "prediction_json": text,
                                     "target": row["target"]}, ensure_ascii=False) + "\n")
    frequency_group_metrics = _frequency_group_metrics(predictions, val_records, train_counts)
    result = {"label": args.label, "checkpoint": str(checkpoint_path), "split": "val",
              "samples": len(val_records), "threshold_rule": "max validation ingredient F1; tie nearest 0.5",
              "selected_threshold": selected_threshold, "metrics": metrics,
              "threshold_scan": curve, "item_loss_attribution": attribution,
              "ingredient_frequency_group_metrics": frequency_group_metrics,
              "rare_class_attribution": rare_groups,
              "loss_components": {"classification": float(cls_losses),
                                  "item_mass": total_item_loss,
                                  "dish_nutrition": val_dish_loss,
                                  "lambda_weighted_total": val_total_loss,
                                  "classification_loss_kind": config.get("training", {}).get("classification_loss", "bce")},
              "normalization": {"item_scale_mode": stats.item_scale_mode,
                                "std_minimum": 1e-3,
                                "classes_at_std_floor": sum(abs(value - 1e-3) < 1e-9
                                                             for value in stats.item_log_std),
                                "train_occurrences_1": sum(value == 1 for value in train_counts.values()),
                                "train_occurrences_le_2": sum(value <= 2 for value in train_counts.values()),
                                "train_occurrences_le_5": sum(value <= 5 for value in train_counts.values()),
                                "item_log_std_min": min(stats.item_log_std),
                                "item_log_std_median": sorted(stats.item_log_std)[len(stats.item_log_std)//2],
                                "item_log_std_max": max(stats.item_log_std)},
              "val_item_huber_loss": total_item_loss,
              "protocol": "val only; train-only vocabulary/scales; attribution reproduces the trainer's per-batch presence normalization and sample-weighted aggregation; no clipping; exact-name matching; missing and extra ingredient weights are penalized"}
    (out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "threshold": selected_threshold,
                      "ingredient_f1": metrics["ingredient_f1"],
                      "item_weight_mae_g": metrics["item_weight_mae_g"],
                      "top_item_loss_classes": attribution[:10], "rare_class_attribution": rare_groups},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/b4_validation_diagnostics")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
