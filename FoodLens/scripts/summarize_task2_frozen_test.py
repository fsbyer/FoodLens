"""Score frozen Task-2 prediction files on one split; never tunes or calibrates."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, load_split
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from scripts.summarize_task2_midterm import fixed_mass_metrics

MODEL_LABELS = ("B1-Free", "B1-Numeric", "B2-ZeroShot", "B3-E4",
                "B3-E4-Calibrated", "B4-Base", "B4-ClassWeighted", "Train-Stats-Baseline")
TEXT_FIELDS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _finite(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _pmae(predictions, records):
    result = {}
    for field in NUTRITION_FIELDS:
        absolute, target_sum, signed_sum = 0.0, 0.0, 0.0
        for prediction, row in zip(predictions, records):
            target = float(row["target"][field])
            pred = _finite(prediction.get(field)) if isinstance(prediction, dict) else None
            pred = pred if pred is not None else 0.0
            absolute += abs(pred - target)
            signed_sum += pred - target
            target_sum += target
        result[field] = {"PMAE_percent": 100.0 * absolute / max(target_sum, 1e-12),
                         "aggregate_bias_percent": 100.0 * signed_sum / max(target_sum, 1e-12)}
    return result


def _flat_row(label, metrics, fixed, metadata, n):
    row = {"model": label, "samples": n,
           "json_valid_rate": metrics["json_valid_rate"],
           "schema_compliance_rate": metrics["schema_compliance_rate"],
           "ingredient_precision": fixed["ingredient_precision"],
           "ingredient_recall": fixed["ingredient_recall"],
           "ingredient_f1": fixed["ingredient_f1"],
           "quality_weighted_recall": fixed["quality_weighted_recall"],
           "union_item_weight_mae_g": fixed["union_item_weight_mae_g"],
           "union_item_weight_mse_g2": fixed["union_item_weight_mse_g2"],
           "fixed_item_weight_mae_g": fixed["fixed_item_weight_mae_g"],
           "fixed_item_weight_mse_g2": fixed["fixed_item_weight_mse_g2"],
           "missed_ingredient_weight_g": fixed["missed_ingredient_weight_g"],
           "false_positive_weight_g": fixed["false_positive_weight_g"],
           "matched_ingredient_weight_abs_error_g": fixed["matched_ingredient_weight_abs_error_g"],
           "inference_seconds": metadata.get("inference_seconds"),
           "samples_per_second": metadata.get("samples_per_second")}
    for field in TEXT_FIELDS:
        row[field] = metrics.get(field)
    for field in NUTRITION_FIELDS:
        row[f"{field}_mae"] = metrics["dish_mae"][field]
        row[f"{field}_mse"] = metrics["dish_mse"][field]
    return row


def run(args):
    if args.split == "test" and not args.confirm_test:
        raise ValueError("Test scoring requires --confirm-test after all configs are frozen")
    annotations_dir = args.annotations_dir.resolve()
    records = load_split(annotations_dir, args.split)
    target_ids = [row["dish_id"] for row in records]
    if len(target_ids) != len(set(target_ids)):
        raise ValueError(f"Duplicate IDs in {args.split} annotation split")
    if args.split == "test" and len(records) != args.expected_samples:
        raise ValueError(f"Expected {args.expected_samples} test rows, found {len(records)}")
    train_records = load_split(annotations_dir, "train")
    train_names = {item["name"] for row in train_records for item in row["target"]["items"]}
    target_rows = [{"dish_id": row["dish_id"], "target": row["target"]} for row in records]
    root = args.predictions_root.resolve()
    common_ids = None
    summaries, flattened = {}, []
    for label in args.models:
        path = root / label / args.split / "predictions.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen prediction file for {label}: {path}")
        pred_rows = _read_jsonl(path)
        ids = [row.get("dish_id") for row in pred_rows]
        if any(not isinstance(value, str) for value in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"{label} has missing or duplicate prediction IDs")
        if set(ids) != set(target_ids):
            absent, extra = set(target_ids) - set(ids), set(ids) - set(target_ids)
            raise ValueError(f"{label} sample scope differs: missing={len(absent)}, extra={len(extra)}")
        if common_ids is None:
            common_ids = set(ids)
        elif set(ids) != common_ids:
            raise ValueError(f"{label} does not use the common sample ID set")
        by_id = {row["dish_id"]: row for row in pred_rows}
        ordered = [by_id[dish_id] for dish_id in target_ids]
        predictions = [row.get("prediction") for row in ordered]
        raw_texts = [row.get("raw_text") or row.get("prediction_json") or "" for row in ordered]
        metrics = evaluate_nutrition_predictions(predictions, target_rows)
        metrics.update(compute_structured_text_metrics(predictions, target_rows, raw_texts))
        pmae = _pmae(predictions, records)
        fixed = fixed_mass_metrics(predictions, target_rows, train_names)
        metadata_path = path.with_name("run_metadata.json")
        if label == "B3-E4-Calibrated" and not metadata_path.is_file():
            metadata_path = root / "B3-E4" / args.split / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        entry = {"model": label, "prediction_file": str(path), "samples": len(ordered),
                 "id_set_matches_split": True, "metrics": metrics,
                 "dish_pmae_and_bias": pmae, "fixed_denominator_mass": fixed,
                 "runtime": {"inference_seconds": metadata.get("inference_seconds"),
                             "samples_per_second": metadata.get("samples_per_second")}}
        summaries[label] = entry
        row = _flat_row(label, metrics, fixed, metadata, len(ordered))
        for field in NUTRITION_FIELDS:
            row[f"{field}_pmae_percent"] = pmae[field]["PMAE_percent"]
            row[f"{field}_aggregate_bias_percent"] = pmae[field]["aggregate_bias_percent"]
        flattened.append(row)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {"split": args.split, "sample_count": len(records),
              "test_confirmed": bool(args.confirm_test),
              "same_sample_ids_for_all_models": True,
              "sample_scope": "exact annotation split IDs; predictions with missing/extra IDs fail",
              "matching": "exact ingredient names; duplicate item names aggregated; invalid outputs retained as zero/empty by shared metric implementation",
              "text_protocol": "shared COCO-caption PTB tokenizer and canonical structured JSON",
              "PMAE": "sum(abs(pred-target))/sum(target)*100; distinct from mean per-sample MAPE",
              "test_labels_used_for": "scoring only; no selection, threshold search, calibration fitting, or model changes",
              "models": summaries}
    (output_dir / f"{args.split}_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = list(flattened[0])
    with (output_dir / f"{args.split}_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flattened)
    (output_dir / f"{args.split}_sample_ids.json").write_text(
        json.dumps(target_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": args.split, "sample_count": len(records),
                      "models": {label: {"F1": summaries[label]["metrics"]["ingredient_f1"],
                                          "CIDEr-D": summaries[label]["metrics"]["CIDEr-D"]}
                                 for label in args.models},
                      "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--expected-samples", type=int, default=506)
    parser.add_argument("--models", nargs="+", choices=MODEL_LABELS, default=MODEL_LABELS,
                        help="Use a subset for validation regression; formal test scoring uses all frozen candidates.")
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT.parent / "annotations")
    parser.add_argument("--predictions-root", type=Path, default=PROJECT / "outputs/final_task2_test/predictions")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/final_task2_test/summary")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
