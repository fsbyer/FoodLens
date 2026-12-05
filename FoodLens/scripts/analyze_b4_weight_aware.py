"""Validation-only weight-aware diagnosis for the three B4 classification-loss runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import (Nutrition5kDataset, build_ingredient_vocab,
                                           collate_nutrition, load_split)
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.training.nutrition_objectives import B4TargetStats, b4_prediction_to_json


LABELS = ("cls1", "cls2", "cls4")
WEIGHT_BINS = (("lt10g", 0.0, 10.0), ("10_25g", 10.0, 25.0),
               ("25_50g", 25.0, 50.0), ("50_100g", 50.0, 100.0),
               ("ge100g", 100.0, None))


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def item_weights(items):
    result = defaultdict(float)
    for item in items:
        result[str(item["name"])] += float(item["weight_g"])
    return dict(result)


def finite_stats(values):
    values = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not values:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}

    def quantile(q):
        position = (len(values) - 1) * q
        low, high = math.floor(position), math.ceil(position)
        return values[low] if low == high else values[low] * (high - position) + values[high] * (position - low)

    return {"n": len(values), "mean": sum(values) / len(values), "median": quantile(0.5),
            "p10": quantile(0.1), "p90": quantile(0.9)}


def metrics_from_saved_rows(rows, val_records):
    totals = Counter()
    true_mass = captured_mass = missed_mass = false_positive_mass = predicted_mass = 0.0
    matched_abs = matched_sq = 0.0
    union_sq = 0.0
    matched_count = 0
    per_dish = []
    group_acc = {name: Counter() for name, _, _ in WEIGHT_BINS}
    category_acc = defaultdict(Counter)

    if len(rows) != len(val_records):
        raise ValueError(f"Prediction row count {len(rows)} != val count {len(val_records)}")
    for prediction_row, val_row in zip(rows, val_records):
        if prediction_row["dish_id"] != val_row["dish_id"]:
            raise ValueError(f"Validation order mismatch: {prediction_row['dish_id']} != {val_row['dish_id']}")
        predicted = item_weights(prediction_row["prediction"].get("items", []))
        target = item_weights(val_row["target"]["items"])
        predicted_mass += sum(predicted.values())
        pnames, tnames = set(predicted), set(target)
        tp, fp, fn = pnames & tnames, pnames - tnames, tnames - pnames
        totals.update(tp=len(tp), fp=len(fp), fn=len(fn))
        dish_true = sum(target.values())
        dish_captured = sum(target[name] for name in tp)
        dish_missed = sum(target[name] for name in fn)
        true_mass += dish_true
        captured_mass += dish_captured
        missed_mass += dish_missed
        false_positive_mass += sum(predicted[name] for name in fp)
        per_dish.append({"model": "", "dish_id": val_row["dish_id"],
                         "true_ingredient_mass_g": dish_true,
                         "captured_true_ingredient_mass_g": dish_captured,
                         "missed_true_ingredient_mass_g": dish_missed,
                         "true_mass_coverage": dish_captured / dish_true if dish_true > 0 else None,
                         "predicted_item_mass_g": sum(predicted.values()),
                         "predicted_to_true_mass_ratio": sum(predicted.values()) / dish_true if dish_true > 0 else None,
                         "tp": len(tp), "fp": len(fp), "fn": len(fn)})
        union_sq += sum((predicted.get(name, 0.0) - target.get(name, 0.0)) ** 2
                        for name in pnames | tnames)

        for name in tnames:
            mass = target[name]
            acc = category_acc[name]
            acc["true_items"] += 1
            acc["true_mass_g"] += mass
            is_tp = name in tp
            acc["tp"] += int(is_tp)
            acc["fn"] += int(not is_tp)
            if is_tp:
                acc["captured_true_mass_g"] += mass
                error = predicted[name] - mass
                matched_abs += abs(error)
                matched_sq += error * error
                matched_count += 1
                acc["matched_abs_error_g"] += abs(error)
            else:
                acc["missed_mass_g"] += mass
            for group_name, lower, upper in WEIGHT_BINS:
                if mass >= lower and (upper is None or mass < upper):
                    group = group_acc[group_name]
                    group["true_items"] += 1
                    group["true_mass_g"] += mass
                    if is_tp:
                        group["tp"] += 1
                        group["captured_true_mass_g"] += mass
                        group["matched_abs_error_g"] += abs(predicted[name] - mass)
                    else:
                        group["fn"] += 1
                        group["missed_mass_g"] += mass
                    break
        for name in fp:
            category_acc[name]["fp"] += 1
            category_acc[name]["false_positive_mass_g"] += predicted[name]

    precision = totals["tp"] / max(1, totals["tp"] + totals["fp"])
    recall = totals["tp"] / max(1, totals["tp"] + totals["fn"])
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    all_abs = matched_abs + missed_mass + false_positive_mass
    union_count = matched_count + totals["fn"] + totals["fp"]
    all_sq = union_sq

    group_result = {}
    for group_name, lower, upper in WEIGHT_BINS:
        value = group_acc[group_name]
        group_result[group_name] = {
            "actual_weight_interval_g": [lower, upper], "true_items": int(value["true_items"]),
            "tp": int(value["tp"]), "missed_fn": int(value["fn"]),
            "recall_by_item_count": value["tp"] / max(1, value["true_items"]),
            "true_mass_g": value["true_mass_g"],
            "captured_true_mass_g": value["captured_true_mass_g"],
            "missed_weight_error_g": value["missed_mass_g"],
            "weight_recall": value["captured_true_mass_g"] / max(1e-12, value["true_mass_g"]),
            "matched_weight_abs_error_g": value["matched_abs_error_g"],
        }

    category_result = {}
    for name, value in category_acc.items():
        tp, fp, fn = int(value["tp"]), int(value["fp"]), int(value["fn"])
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        category_result[name] = {
            "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / max(1e-12, p + r),
            "true_items": int(value["true_items"]), "true_mass_g": value["true_mass_g"],
            "captured_true_mass_g": value["captured_true_mass_g"],
            "missed_mass_g": value["missed_mass_g"],
            "matched_abs_error_g": value["matched_abs_error_g"],
            "false_positive_mass_g": value["false_positive_mass_g"],
        }

    dish_coverages = [row["true_mass_coverage"] for row in per_dish if row["true_mass_coverage"] is not None]
    dish_mass_ratios = [row["predicted_to_true_mass_ratio"] for row in per_dish
                        if row["predicted_to_true_mass_ratio"] is not None]
    return {
        "counts": {"tp": int(totals["tp"]), "fp": int(totals["fp"]), "fn": int(totals["fn"])},
        "ingredient_precision": precision, "ingredient_recall": recall, "ingredient_f1": f1,
        "item_weight_error_decomposition_g": {
            "missed_weight_total_g": missed_mass, "false_positive_weight_total_g": false_positive_mass,
            "matched_weight_abs_error_total_g": matched_abs,
            "matched_weight_mae_g": matched_abs / max(1, matched_count),
            "matched_weight_mse_g2": matched_sq / max(1, matched_count),
            "union_weight_abs_error_total_g": all_abs,
            "union_weight_mae_g": all_abs / max(1, union_count),
            "union_weight_mse_g2": all_sq / max(1, union_count),
            "union_pairs": union_count, "matched_pairs": matched_count,
        },
        "mass_coverage": {
            "total_true_ingredient_mass_g": true_mass,
            "captured_true_ingredient_mass_g": captured_mass,
            "aggregate_weighted_recall": captured_mass / max(1e-12, true_mass),
            "mean_per_dish_true_mass_coverage": finite_stats(dish_coverages)["mean"],
            "per_dish_true_mass_coverage_distribution": finite_stats(dish_coverages),
            "predicted_item_mass_g": predicted_mass,
            "predicted_to_true_mass_ratio_aggregate": predicted_mass / max(1e-12, true_mass),
            "per_dish_predicted_to_true_mass_ratio": finite_stats(dish_mass_ratios),
        },
        "actual_weight_bin_metrics": group_result,
        "ingredient_metrics": category_result,
        "per_dish": per_dish,
    }


@torch.inference_mode()
def infer_raw_heads(checkpoint_path: Path, val_records):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")
    vocab = build_ingredient_vocab(train_records)
    stats = B4TargetStats.from_dict(checkpoint["target_stats"])
    names = tuple(name for name, _ in sorted(vocab.items(), key=lambda pair: pair[1]))
    if names != stats.ingredient_names:
        raise ValueError("Train ingredient vocabulary differs from checkpoint target statistics")
    _, transform = build_transforms(int(data_cfg["image_size"]))
    dataset = Nutrition5kDataset(val_records, paths["image_root"], vocab, transform)
    loader = DataLoader(dataset, batch_size=min(8, int(train_cfg["batch_size"])), shuffle=False,
                        num_workers=int(data_cfg.get("num_workers", 0)),
                        pin_memory=torch.cuda.is_available(), collate_fn=collate_nutrition)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = B4NutritionNet(len(vocab), backbone_name=str(model_cfg["backbone_name"]),
                           dropout=float(model_cfg["dropout"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    logits, masses, dish = [], [], []
    for batch in loader:
        output = model(batch["image"].to(device, non_blocking=True))
        logits.append(output["ingredient_logits"].float().cpu())
        masses.append(output["item_mass_normalized"].float().cpu())
        dish.append(output["dish_nutrition_normalized"].float().cpu())
    logits, masses, dish = torch.cat(logits), torch.cat(masses), torch.cat(dish)
    if logits.shape[0] != len(val_records):
        raise ValueError("Inference did not cover the full validation split")
    return logits, masses, dish, stats, names


def scan_thresholds(logits, masses, dish, stats, val_records, f1_threshold_from_saved):
    target_rows = [{"dish_id": row["dish_id"], "target": row["target"]} for row in val_records]
    candidates = [round(0.05 + 0.025 * index, 3) for index in range(35)]
    curve = []
    for threshold in candidates:
        predictions = [b4_prediction_to_json({"ingredient_logits": logits[index],
                                               "item_mass_normalized": masses[index],
                                               "dish_nutrition_normalized": dish[index]},
                                              stats, threshold=threshold)
                      for index in range(len(val_records))]
        metrics = evaluate_nutrition_predictions(predictions, target_rows)
        mass = metrics_from_saved_rows(
            [{"dish_id": row["dish_id"], "prediction": prediction}
             for row, prediction in zip(val_records, predictions)], val_records)
        decomposition = mass["item_weight_error_decomposition_g"]
        curve.append({"threshold": threshold, "ingredient_precision": metrics["ingredient_precision"],
                      "ingredient_recall": metrics["ingredient_recall"],
                      "ingredient_f1": metrics["ingredient_f1"],
                      "item_weight_mae_g": metrics["item_weight_mae_g"],
                      "item_weight_mse_g2": metrics["item_weight_mse_g2"],
                      "item_weight_pairs": metrics["item_weight_pairs"],
                      "tp": mass["counts"]["tp"], "fp": mass["counts"]["fp"],
                      "fn": mass["counts"]["fn"],
                      "weight_recall": mass["mass_coverage"]["aggregate_weighted_recall"],
                      "missed_weight_total_g": decomposition["missed_weight_total_g"],
                      "false_positive_weight_total_g": decomposition["false_positive_weight_total_g"],
                      "matched_weight_abs_error_total_g": decomposition["matched_weight_abs_error_total_g"]})
    best_f1_row = dict(max(curve, key=lambda row: (row["ingredient_f1"],
                                                    -abs(row["threshold"] - 0.5), row["threshold"])))
    best_mae_row = dict(min(curve, key=lambda row: (row["item_weight_mae_g"],
                                                     abs(row["threshold"] - best_f1_row["threshold"]))))
    best_mse_row = dict(min(curve, key=lambda row: (row["item_weight_mse_g2"],
                                                     abs(row["threshold"] - best_f1_row["threshold"]))))
    best_f1_row["selected_by"] = "F1"
    best_mae_row["selected_by"] = "item_weight_MAE"
    best_mse_row["selected_by"] = "item_weight_MSE"
    return curve, {"best_f1": best_f1_row, "best_item_weight_mae": best_mae_row,
                   "best_item_weight_mse": best_mse_row,
                   "stored_f1_threshold": f1_threshold_from_saved,
                   "mae_threshold_delta_from_f1": best_mae_row["threshold"] - best_f1_row["threshold"],
                   "mse_threshold_delta_from_f1": best_mse_row["threshold"] - best_f1_row["threshold"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-dir", type=Path, default=PROJECT / "outputs/b4_final_local/validation")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/b4_weight_aware_diagnostic_20261203")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    saved_rows, summaries, checkpoints = {}, {}, {}
    for label in LABELS:
        folder = args.validation_dir / label
        summaries[label] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        checkpoints[label] = Path(summaries[label]["checkpoint"])
        saved_rows[label] = load_jsonl(folder / "val_predictions.jsonl")

    first_ckpt = torch.load(checkpoints["cls1"], map_location="cpu", weights_only=False)
    paths = first_ckpt["config"]["paths"]
    train_records = load_split(paths["annotations_dir"], "train")
    val_records = load_split(paths["annotations_dir"], "val")
    train_counts = Counter(name for row in train_records
                           for name in {item["name"] for item in row["target"]["items"]})
    val_ids = [row["dish_id"] for row in val_records]
    for label in LABELS:
        if [row["dish_id"] for row in saved_rows[label]] != val_ids:
            raise ValueError(f"{label} predictions do not match fixed validation order")

    models, category_deltas, per_dish_rows = {}, {}, []
    for label in LABELS:
        result = metrics_from_saved_rows(saved_rows[label], val_records)
        result["prediction_threshold"] = summaries[label]["selected_threshold"]
        result["stored_metrics"] = summaries[label]["metrics"]
        result["training_frequency_for_ingredients"] = {
            name: train_counts.get(name, 0) for name in result["ingredient_metrics"]}
        models[label] = result
        for row in result["per_dish"]:
            row["model"] = label
            per_dish_rows.append(row)

    base_categories = models["cls1"]["ingredient_metrics"]
    for label in ("cls2", "cls4"):
        deltas = []
        current_categories = models[label]["ingredient_metrics"]
        for name in set(base_categories) | set(current_categories):
            base = base_categories.get(name, {})
            current = current_categories.get(name, {})
            deltas.append({"ingredient": name, "train_positive_images": train_counts.get(name, 0),
                           "val_true_items": current.get("true_items", base.get("true_items", 0)),
                           "true_mass_g": current.get("true_mass_g", base.get("true_mass_g", 0.0)),
                           "delta_f1_vs_cls1": current.get("f1", 0.0) - base.get("f1", 0.0),
                           "delta_tp_vs_cls1": current.get("tp", 0) - base.get("tp", 0),
                           "delta_fp_vs_cls1": current.get("fp", 0) - base.get("fp", 0),
                           "delta_fn_vs_cls1": current.get("fn", 0) - base.get("fn", 0),
                           "delta_captured_true_mass_g_vs_cls1": current.get("captured_true_mass_g", 0.0) - base.get("captured_true_mass_g", 0.0),
                           "delta_missed_mass_g_vs_cls1": current.get("missed_mass_g", 0.0) - base.get("missed_mass_g", 0.0)})
        deltas.sort(key=lambda row: (-row["delta_f1_vs_cls1"], -row["delta_tp_vs_cls1"], row["ingredient"]))
        category_deltas[label] = deltas

    threshold_results, threshold_curves = {}, {}
    raw_output_meta = {}
    for label in LABELS:
        print(f"Validation-only inference for {label}...", flush=True)
        logits, masses, dish, stats, names = infer_raw_heads(checkpoints[label], val_records)
        curve, selection = scan_thresholds(logits, masses, dish, stats, val_records,
                                           summaries[label]["selected_threshold"])
        threshold_results[label] = selection
        threshold_curves[label] = curve
        target_presence = np.zeros((len(val_records), len(names)), dtype=np.uint8)
        target_weights = np.zeros((len(val_records), len(names)), dtype=np.float32)
        for row_index, record in enumerate(val_records):
            for item in record["target"]["items"]:
                if item["name"] not in names:
                    # Validation-only ingredients unseen in train have no classifier column.
                    # They remain in the evaluator's target rows and count as false negatives.
                    continue
                class_index = names.index(item["name"])
                target_presence[row_index, class_index] = 1
                target_weights[row_index, class_index] += float(item["weight_g"])
        raw_path = args.output_dir / f"raw_val_heads_{label}.npz"
        np.savez_compressed(raw_path,
                            dish_ids=np.asarray(val_ids, dtype=str),
                            ingredient_names=np.asarray(names, dtype=str),
                            probabilities=torch.sigmoid(logits).numpy().astype(np.float32),
                            predicted_weights_g=np.stack([
                                [max(0.0, math.expm1(max(-20.0, min(40.0,
                                    float(masses[i, j]) * stats.item_log_std[j] + stats.item_log_mean[j]))))
                                 for j in range(len(names))] for i in range(len(val_records))]).astype(np.float32),
                            target_presence=target_presence, target_weights_g=target_weights)
        raw_output_meta[label] = {"file": raw_path.name, "shape": [len(val_records), len(names)],
                                  "checkpoint": str(checkpoints[label])}

    with (args.output_dir / "weight_bin_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["model", "weight_bin", "lower_g", "upper_g", "true_items", "tp", "missed_fn",
                  "recall_by_item_count", "true_mass_g", "captured_true_mass_g", "missed_weight_error_g",
                  "weight_recall", "matched_weight_abs_error_g"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label in LABELS:
            for name, value in models[label]["actual_weight_bin_metrics"].items():
                lower, upper = value["actual_weight_interval_g"]
                writer.writerow({"model": label, "weight_bin": name, "lower_g": lower, "upper_g": upper,
                                 **{key: value[key] for key in fields[4:]}})

    with (args.output_dir / "category_f1_deltas.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["comparison", *category_deltas["cls2"][0].keys()]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, rows in category_deltas.items():
            for row in rows:
                writer.writerow({"comparison": label, **row})

    with (args.output_dir / "per_dish_mass_coverage.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(per_dish_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_dish_rows)

    with (args.output_dir / "threshold_scan.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["model", *threshold_curves["cls1"][0].keys()]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, rows in threshold_curves.items():
            for row in rows:
                writer.writerow({"model": label, **row})

    report = {"split": "validation_only", "n_validation_dishes": len(val_records),
              "train_only_frequency_source": str(paths["annotations_dir"]),
              "raw_probabilities_previously_saved": False,
              "raw_heads_recomputed_from_existing_checkpoints_without_training": raw_output_meta,
              "weight_bins": [{"name": name, "lower_g": lower, "upper_g": upper}
                              for name, lower, upper in WEIGHT_BINS],
              "definitions": {
                  "weight_bin_unit": "one exact ingredient name aggregated within each dish; bin by its ground-truth grams",
                  "weight_recall": "sum of true grams for exactly detected ingredient-dish pairs / sum of all true ingredient grams",
                  "missed_weight_error": "full ground-truth grams for false-negative ingredient-dish pairs",
                  "false_positive_weight": "predicted grams for names absent from that dish ground truth",
                  "matched_weight_error": "absolute or squared predicted-minus-true grams for exact-name matches",
                  "per_dish_true_mass_coverage": "true mass of correctly detected ingredients / that dish's total annotated ingredient mass",
                  "union_metric": "same exact-name union error convention as the existing B4 evaluator",
                  "threshold_grid": "0.05 to 0.90 inclusive, step 0.025; same prior validation grid; tie MAE/MSE by nearest F1-best threshold",
                  "f1_delta_caveat": "per-category delta F1 is descriptive and not an additive decomposition of micro F1",
              },
              "models": models, "category_deltas_vs_cls1": category_deltas,
              "threshold_objective_comparison": threshold_results,
              "interpretation": "No checkpoint was modified and threshold candidates are diagnostic only; no deployment threshold was changed.",
              "test_split_used": False}
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps({label: {
        "F1": models[label]["ingredient_f1"],
        "weighted_recall": models[label]["mass_coverage"]["aggregate_weighted_recall"],
        "missed_g": models[label]["item_weight_error_decomposition_g"]["missed_weight_total_g"],
        "false_positive_g": models[label]["item_weight_error_decomposition_g"]["false_positive_weight_total_g"],
        "matched_MAE": models[label]["item_weight_error_decomposition_g"]["matched_weight_mae_g"],
        "union_MAE": models[label]["item_weight_error_decomposition_g"]["union_weight_mae_g"],
        "thresholds": threshold_results[label],
    } for label in LABELS}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
