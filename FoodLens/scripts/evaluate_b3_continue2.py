"""Compare B3 Epoch-3 and continuation BF16 outputs on the fixed validation split."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from scripts.summarize_task2_midterm import fixed_mass_metrics, read_jsonl

BASELINE = ROOT / "outputs/qwen3vl_inference/b3_epoch03_bf16/val/predictions.jsonl"
DATA_DIR = ROOT / "data/cloud_qwen3vl"
DEFAULT_OUT = ROOT / "outputs/qwen3vl_qlora_continue2_stable/bf16_validation_comparison"
TEXT_FIELDS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")


def _load_val_targets(path: Path):
    records = read_jsonl(path)
    return [{"dish_id": row["dish_id"], "target": json.loads(row["target_json"])} for row in records]


def _check_inference_metadata(label, prediction_path, expected_adapter, *, allow_legacy=False):
    metadata_path = prediction_path.parent / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing inference metadata for {label}: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {"model_id": "Qwen/Qwen3-VL-8B-Instruct", "quantized": False,
                "split": "val", "samples": 414}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"{label} inference metadata mismatch for {key}: {metadata.get(key)!r}")
    adapter = str(metadata.get("adapter") or "").replace("\\", "/").rstrip("/")
    if not adapter.endswith(expected_adapter):
        raise ValueError(f"{label} adapter mismatch: expected suffix {expected_adapter!r}, got {adapter!r}")
    decoding = metadata.get("decoding", {})
    if decoding.get("do_sample") is not False or decoding.get("max_new_tokens") != 256:
        raise ValueError(f"{label} decoding configuration differs from the frozen protocol")
    preprocessing = metadata.get("preprocessing")
    if preprocessing is None and allow_legacy:
        preprocessing = {"min_pixels": 200704, "max_pixels": 401408}
    if preprocessing != {"min_pixels": 200704, "max_pixels": 401408}:
        raise ValueError(f"{label} image preprocessing differs from the frozen protocol: {preprocessing}")
    batch_size = metadata.get("evaluation_batch_size")
    if batch_size is None and allow_legacy:
        batch_size = 4
    if batch_size != 4:
        raise ValueError(f"{label} evaluation batch size differs from the frozen protocol: {batch_size}")
    dtype = metadata.get("inference_dtype")
    if dtype is None and allow_legacy:
        dtype = "bfloat16 (legacy run on BF16-capable A100; metadata omitted dtype)"
    elif dtype != "bfloat16":
        raise ValueError(f"{label} inference dtype is not BF16: {dtype}")
    return {"metadata_file": str(metadata_path), "inference_dtype": dtype,
            "legacy_defaults_applied": allow_legacy and any(
                key not in metadata for key in ("preprocessing", "evaluation_batch_size", "inference_dtype"))}


def _score(label, prediction_path, targets, train_names):
    source = read_jsonl(prediction_path)
    by_id = {}
    for row in source:
        dish_id = row.get("dish_id")
        if dish_id in by_id:
            raise ValueError(f"Duplicate dish_id in {label}: {dish_id}")
        by_id[dish_id] = row
    expected = [row["dish_id"] for row in targets]
    if len(source) != len(expected) or set(by_id) != set(expected):
        raise ValueError(f"{label} predictions do not exactly cover the 414 validation dishes")
    aligned = [by_id[dish_id] for dish_id in expected]
    predictions = [row.get("prediction") for row in aligned]
    metrics = evaluate_nutrition_predictions(predictions, targets)
    fixed = fixed_mass_metrics(predictions, targets, train_names)
    text = compute_structured_text_metrics(
        predictions, targets, [row.get("raw_text", row.get("prediction_json", "")) for row in aligned])
    dish_pmae = {}
    dish_aggregate_bias = {}
    for field in NUTRITION_FIELDS:
        errors = [float(prediction[field]) - float(row["target"][field])
                  for prediction, row in zip(predictions, targets)]
        denominator = sum(float(row["target"][field]) for row in targets)
        dish_pmae[field] = 100.0 * sum(abs(error) for error in errors) / max(1e-12, denominator)
        dish_aggregate_bias[field] = 100.0 * sum(errors) / max(1e-12, denominator)
    six_mse = {"fixed_item_weight_mse_g2": fixed["fixed_item_weight_mse_g2"],
               **{f"{field}_mse": metrics["dish_mse"][field] for field in NUTRITION_FIELDS}}
    return {
        "label": label, "prediction_file": str(prediction_path), "samples": len(predictions),
        "json_valid_rate": metrics["json_valid_rate"],
        "schema_compliance_rate": metrics["schema_compliance_rate"],
        "ingredient_precision": metrics["ingredient_precision"],
        "ingredient_recall": metrics["ingredient_recall"],
        "ingredient_f1": metrics["ingredient_f1"],
        "quality_weighted_recall": fixed["quality_weighted_recall"],
        "true_ingredient_mass_g": fixed["true_ingredient_mass_g"],
        "captured_true_ingredient_mass_g": fixed["captured_true_ingredient_mass_g"],
        "union_item_weight_mae_g": fixed["union_item_weight_mae_g"],
        "union_item_weight_mse_g2": fixed["union_item_weight_mse_g2"],
        "union_item_weight_pairs": fixed["union_item_weight_pairs"],
        "union_item_weight_abs_error_total_g": fixed["union_item_weight_abs_error_total_g"],
        "fixed_item_weight_mae_g": fixed["fixed_item_weight_mae_g"],
        "fixed_item_weight_mse_g2": fixed["fixed_item_weight_mse_g2"],
        "fixed_denominator_pairs": fixed["fixed_denominator_pairs"],
        "fixed_denominator_axis_size": fixed["fixed_denominator_axis_size"],
        "missed_ingredient_weight_g": fixed["missed_ingredient_weight_g"],
        "false_positive_weight_g": fixed["false_positive_weight_g"],
        "matched_ingredient_weight_abs_error_g": fixed["matched_ingredient_weight_abs_error_g"],
        "missed_abs_error_share": fixed["missed_abs_error_share"],
        "false_positive_abs_error_share": fixed["false_positive_abs_error_share"],
        "matched_abs_error_share": fixed["matched_abs_error_share"],
        "dish_mae": metrics["dish_mae"], "dish_mse": metrics["dish_mse"],
        "dish_PMAE_percent": dish_pmae, "dish_aggregate_bias_percent": dish_aggregate_bias,
        "six_numeric_mse": six_mse,
        "text_metrics": {key: text[key] for key in TEXT_FIELDS},
    }


def _directions(row):
    return [row["ingredient_f1"],
            1.0 / max(1e-12, row["fixed_item_weight_mae_g"]),
            *[1.0 / max(1e-12, value) for value in row["six_numeric_mse"].values()]]


def _dominates(left, right):
    a, b = _directions(left), _directions(right)
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--val-manifest", type=Path, default=DATA_DIR / "val.jsonl")
    parser.add_argument("--train-vocab", type=Path, default=DATA_DIR / "ingredient_vocab_train.json")
    parser.add_argument("--candidate", action="append", default=[], metavar="LABEL=PATH",
                        help="Repeat for each BF16 candidate; paths point to predictions.jsonl.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    targets = _load_val_targets(args.val_manifest)
    if len(targets) != 414 or len({row["dish_id"] for row in targets}) != 414:
        raise ValueError("Expected the fixed 414-dish validation manifest")
    vocab_payload = json.loads(args.train_vocab.read_text(encoding="utf-8"))
    if vocab_payload.get("source_split") != "train":
        raise ValueError("The ingredient vocabulary must be the training-split vocabulary")
    train_names = set(vocab_payload["ingredient_names"])

    protocol_checks = {
        "B3-Epoch3-BF16": _check_inference_metadata(
            "B3-Epoch3-BF16", args.baseline, "outputs/qwen3vl_qlora/epoch_03", allow_legacy=True)}
    rows = [_score("B3-Epoch3-BF16", args.baseline, targets, train_names)]
    for item in args.candidate:
        if "=" not in item:
            raise ValueError("Candidates must use LABEL=PATH")
        label, path = item.split("=", 1)
        candidate_path = Path(path)
        expected_adapter = (f"outputs/qwen3vl_qlora_continue2_stable/epoch_{int(label[-1]):02d}"
                            if label.endswith(("1", "2")) else "")
        if not expected_adapter:
            raise ValueError(f"Candidate label must end in epoch number 1 or 2: {label}")
        protocol_checks[label] = _check_inference_metadata(label, candidate_path, expected_adapter)
        rows.append(_score(label, candidate_path, targets, train_names))
    baseline = rows[0]
    for row in rows:
        ratios = [row["ingredient_f1"] / max(1e-12, baseline["ingredient_f1"]),
                  baseline["fixed_item_weight_mae_g"] / max(1e-12, row["fixed_item_weight_mae_g"])]
        ratios.extend(baseline["six_numeric_mse"][key] / max(1e-12, row["six_numeric_mse"][key])
                      for key in baseline["six_numeric_mse"])
        row["normalized_composite_score"] = math.exp(sum(math.log(max(1e-12, value)) for value in ratios) / len(ratios))
        row["hard_output_eligible"] = row["json_valid_rate"] == 1.0 and row["schema_compliance_rate"] == 1.0
    eligible = [row for row in rows if row["hard_output_eligible"]]
    for row in rows:
        row["pareto_dominated"] = any(_dominates(other, row) for other in eligible if other is not row)
    if not eligible:
        winner = None
    else:
        frontier = [row for row in eligible if not row["pareto_dominated"]]
        winner = max(frontier, key=lambda row: (row["normalized_composite_score"],
                                                 row["ingredient_f1"],
                                                 -row["fixed_item_weight_mae_g"]))
    result = {
        "split": "fixed validation only; no test split read",
        "samples": 414,
        "inference_protocol_checks": protocol_checks,
        "selection_rule": {
            "hard_gate": "JSON valid rate and schema compliance must both be 100%",
            "pareto_dimensions": ["ingredient_f1 (higher)", "fixed_item_weight_mae_g (lower)",
                                  "fixed_item_weight_mse_g2 and five dish-level MSEs (lower)"],
            "tie_break_score": "geometric mean of eight ratios against Epoch3 BF16: ingredient F1, fixed-axis item-weight MAE, and six numeric MSEs; CIDEr-D is reported but is not a selector",
            "candidate_pool": "Epoch3 BF16 baseline plus all provided continuation BF16 predictions",
        },
        "selected_candidate": winner["label"] if winner else None,
        "metrics": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                             encoding="utf-8")
    flat_rows = []
    for row in rows:
        flat = {key: row[key] for key in (
            "label", "samples", "json_valid_rate", "schema_compliance_rate", "ingredient_precision",
            "ingredient_recall", "ingredient_f1", "quality_weighted_recall", "true_ingredient_mass_g",
            "captured_true_ingredient_mass_g", "union_item_weight_pairs", "union_item_weight_mae_g",
            "union_item_weight_mse_g2", "union_item_weight_abs_error_total_g", "fixed_denominator_axis_size",
            "fixed_denominator_pairs", "fixed_item_weight_mae_g", "fixed_item_weight_mse_g2",
            "missed_ingredient_weight_g", "false_positive_weight_g",
            "matched_ingredient_weight_abs_error_g", "missed_abs_error_share",
            "false_positive_abs_error_share", "matched_abs_error_share",
            "normalized_composite_score", "hard_output_eligible", "pareto_dominated")}
        flat.update(row["six_numeric_mse"])
        for field in NUTRITION_FIELDS:
            flat[f"{field}_mae"] = row["dish_mae"][field]
            flat[f"{field}_mse"] = row["dish_mse"][field]
            flat[f"{field}_PMAE_percent"] = row["dish_PMAE_percent"][field]
            flat[f"{field}_aggregate_bias_percent"] = row["dish_aggregate_bias_percent"][field]
        flat.update(row["text_metrics"])
        flat_rows.append(flat)
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
        writer.writeheader(); writer.writerows(flat_rows)
    print(json.dumps({"comparison": str(args.output_dir / "comparison.json"),
                      "selected_candidate": result["selected_candidate"],
                      "scores": [{"label": row["label"], "F1": row["ingredient_f1"],
                                  "fixed_MAE": row["fixed_item_weight_mae_g"],
                                  "six_MSE": row["six_numeric_mse"],
                                  "score": row["normalized_composite_score"],
                                  "pareto_dominated": row["pareto_dominated"]} for row in rows]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
