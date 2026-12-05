"""Cross-fitted validation diagnostic for systematic B3 numeric scale bias."""
from __future__ import annotations

import json
import argparse
import hashlib
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from scripts.summarize_task2_midterm import read_jsonl, fixed_mass_metrics

SOURCE = ROOT / "cloud_results/FoodLens_B2_B3_Results/outputs/qwen3vl_inference/b3_epoch03_bf16/val/predictions.jsonl"
OUT = ROOT / "outputs/task2_final_acceptance/b3_scale_calibration_diagnostic.json"
VAL_MANIFEST = ROOT / "data/cloud_qwen3vl/val.jsonl"
TRAIN_VOCAB = ROOT / "data/cloud_qwen3vl/ingredient_vocab_train.json"
FOLDS = 5
SEED = 20261203
DISH_NUMERIC_FIELDS = NUTRITION_FIELDS[1:]


def aggregate_items(items):
    result = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            mass = float(item.get("weight_g", 0.0))
            result[item["name"]] = result.get(item["name"], 0.0) + mass
    return result


def calibrated_dish_values(prediction, scales):
    result = dict(prediction)
    for field in NUTRITION_FIELDS:
        result[field] = round(float(prediction[field]) * scales[field], 1)
    return result


def calibrated_coherent_mass(prediction, scales):
    result = calibrated_dish_values(prediction, scales)
    result["items"] = [{"name": item["name"], "weight_g": round(float(item["weight_g"]) * scales["total_weight_g"], 1)}
                        for item in prediction.get("items", [])]
    return result


def fit_scales(indices, records):
    target_totals = {field: 0.0 for field in NUTRITION_FIELDS}
    pred_totals = {field: 0.0 for field in NUTRITION_FIELDS}
    for index in indices:
        row = records[index]
        prediction = row["prediction"]
        for field in NUTRITION_FIELDS:
            target_totals[field] += float(row["target"][field])
            pred_totals[field] += float(prediction[field])
    scales = {field: target_totals[field] / max(1e-12, pred_totals[field]) for field in NUTRITION_FIELDS}
    scales["mass"] = scales["total_weight_g"]
    for field in DISH_NUMERIC_FIELDS:
        scales[field] = target_totals[field] / max(1e-12, pred_totals[field])
    return scales


def summary(predictions, records, vocab, *, include_text=False):
    targets = [{"dish_id": row["dish_id"], "target": row["target"]} for row in records]
    metrics = evaluate_nutrition_predictions(predictions, targets)
    masses = fixed_mass_metrics(predictions, targets, vocab)
    pmae = {}
    bias = {}
    for field in NUTRITION_FIELDS:
        absolute = [abs(float(pred[field]) - float(row["target"][field]))
                    for pred, row in zip(predictions, records)]
        signed = [float(pred[field]) - float(row["target"][field])
                  for pred, row in zip(predictions, records)]
        total_target = sum(float(row["target"][field]) for row in records)
        pmae[field] = 100.0 * sum(absolute) / max(1e-12, total_target)
        bias[field] = 100.0 * sum(signed) / max(1e-12, total_target)
    text = {}
    if include_text:
        raw_text = [json.dumps(pred, ensure_ascii=False, separators=(",", ":")) for pred in predictions]
        text = compute_structured_text_metrics(predictions, targets, raw_text)
    return {"ingredient_f1": metrics["ingredient_f1"],
            "quality_weighted_recall": masses["quality_weighted_recall"],
            "union_item_weight_mae_g": masses["union_item_weight_mae_g"],
            "union_item_weight_mse_g2": masses["union_item_weight_mse_g2"],
            "fixed_item_weight_mae_g": masses["fixed_item_weight_mae_g"],
            "text_metrics": text,
            "dish_mae": metrics["dish_mae"], "dish_mse": metrics["dish_mse"],
            "dish_PMAE_percent": pmae, "dish_aggregate_bias_percent": bias}


def main():
    parser = argparse.ArgumentParser(description="Five-fold OOF diagnostic for one frozen B3 checkpoint.")
    parser.add_argument("--source", type=Path, default=SOURCE,
                        help="Validation predictions for the exact checkpoint being calibrated.")
    parser.add_argument("--output", type=Path, default=OUT,
                        help="Diagnostic JSON path; companion OOF/calibration files use its directory.")
    parser.add_argument("--val-manifest", type=Path, default=VAL_MANIFEST)
    parser.add_argument("--train-vocab", type=Path, default=TRAIN_VOCAB)
    args = parser.parse_args()

    records = read_jsonl(args.source)
    if len(records) != 414:
        raise ValueError(f"Expected 414 B3 validation rows, got {len(records)}")
    manifest = read_jsonl(args.val_manifest)
    if len(manifest) != 414 or {row["dish_id"] for row in records} != {row["dish_id"] for row in manifest}:
        raise ValueError("B3 prediction IDs do not exactly match the fixed 414-dish validation manifest")
    manifest_targets = {row["dish_id"]: json.loads(row["target_json"]) for row in manifest}
    if any(row.get("target") != manifest_targets[row["dish_id"]] for row in records):
        raise ValueError("B3 prediction targets differ from the fixed validation manifest")
    vocab_payload = json.loads(args.train_vocab.read_text(encoding="utf-8"))
    if vocab_payload.get("source_split") != "train":
        raise ValueError("Calibration ingredient vocabulary must come from the training split")
    vocab = set(vocab_payload["ingredient_names"])
    metadata_path = args.source.parent / "run_metadata.json"
    source_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    source_sha256 = hashlib.sha256(args.source.read_bytes()).hexdigest()
    order = list(range(len(records)))
    random.Random(SEED).shuffle(order)
    fold_ids = [order[index::FOLDS] for index in range(FOLDS)]
    heldout_base, heldout_dish_cal, heldout_coherent_cal = {}, {}, {}
    fold_results = []
    scale_rows = []
    for fold, test_indices in enumerate(fold_ids):
        train_indices = sorted(set(range(len(records))) - set(test_indices))
        scales = fit_scales(train_indices, records)
        scale_rows.append({"fold": fold + 1, "fit_rows": len(train_indices), "heldout_rows": len(test_indices), **scales})
        fold_records = [records[index] for index in test_indices]
        base = [row["prediction"] for row in fold_records]
        dish_corrected = [calibrated_dish_values(row["prediction"], scales) for row in fold_records]
        coherent_corrected = [calibrated_coherent_mass(row["prediction"], scales) for row in fold_records]
        for index, pred_base, pred_dish, pred_coherent in zip(test_indices, base, dish_corrected, coherent_corrected):
            heldout_base[index] = pred_base
            heldout_dish_cal[index] = pred_dish
            heldout_coherent_cal[index] = pred_coherent
        before, after_dish, after_coherent = (summary(base, fold_records, vocab),
                                               summary(dish_corrected, fold_records, vocab),
                                               summary(coherent_corrected, fold_records, vocab))
        fold_results.append({"fold": fold + 1, "scales": scales,
                             "baseline": before, "dish_only_calibrated": after_dish,
                             "dish_and_item_mass_calibrated": after_coherent,
                             "dish_only_delta": {
                                 f"{field}_PMAE_pp": after_dish["dish_PMAE_percent"][field] - before["dish_PMAE_percent"][field]
                                 for field in NUTRITION_FIELDS},
                             "coherent_mass_delta_item_mae_g": after_coherent["union_item_weight_mae_g"] - before["union_item_weight_mae_g"]})
    all_base = [heldout_base[index] for index in range(len(records))]
    all_dish_cal = [heldout_dish_cal[index] for index in range(len(records))]
    all_coherent_cal = [heldout_coherent_cal[index] for index in range(len(records))]
    aggregate = {"baseline": summary(all_base, records, vocab, include_text=True),
                 "dish_only_calibrated": summary(all_dish_cal, records, vocab, include_text=True),
                 "dish_and_item_mass_calibrated": summary(all_coherent_cal, records, vocab, include_text=True)}
    baseline, dish_cal, coherent_cal = (aggregate["baseline"], aggregate["dish_only_calibrated"],
                                        aggregate["dish_and_item_mass_calibrated"])
    aggregate["dish_only_delta"] = {
        f"{field}_PMAE_pp": dish_cal["dish_PMAE_percent"][field] - baseline["dish_PMAE_percent"][field]
        for field in NUTRITION_FIELDS
    }
    aggregate["coherent_mass_delta"] = {
        "item_weight_MAE_g": coherent_cal["union_item_weight_mae_g"] - baseline["union_item_weight_mae_g"],
        "item_weight_MSE_g2": coherent_cal["union_item_weight_mse_g2"] - baseline["union_item_weight_mse_g2"],
        "fixed_item_weight_MAE_g": coherent_cal["fixed_item_weight_mae_g"] - baseline["fixed_item_weight_mae_g"],
    }
    full_val_scales = fit_scales(range(len(records)), records)
    result = {
        "purpose": "diagnose only whether a single multiplicative scale learned on a separate validation fold generalizes to held-out validation rows",
        "split": "validation 5-fold cross-fitting only; no official test read",
        "calibration_rule": "fit aggregate target_sum/prediction_sum on four validation folds; compare scaling five dish-level numeric fields independently with applying the total-weight factor to visible item weights as well",
        "seed": SEED,
        "source_prediction_file": str(args.source),
        "source_prediction_sha256": source_sha256,
        "source_adapter": source_metadata.get("adapter"),
        "folds": scale_rows,
        "full_validation_scales_for_optional_frozen_test_config": full_val_scales,
        "aggregate_cross_fitted": aggregate,
        "per_fold_results": fold_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    oof_path = args.output.parent / "b3_dish_calibration_oof_predictions.jsonl"
    with oof_path.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(records):
            output_row = dict(row)
            output_row["prediction"] = all_dish_cal[index]
            output_row["prediction_json"] = json.dumps(all_dish_cal[index], ensure_ascii=False, separators=(",", ":"))
            output_row["numeric_calibration"] = "5-fold validation out-of-fold; dish fields only; item weights unchanged"
            stream.write(json.dumps(output_row, ensure_ascii=False) + "\n")
    frozen_payload = {
        "version": 1,
        "source_split": "validation",
        "source_samples": len(records),
        "method": "per-field multiplicative aggregate calibration: target_sum / predicted_sum",
        "applies_to": list(NUTRITION_FIELDS),
        "does_not_apply_to": ["items[*].weight_g"],
        "scales": {field: full_val_scales[field] for field in NUTRITION_FIELDS},
        "crossfit_evidence_file": args.output.name,
        "fit_on_full_validation_after_5fold_oof_diagnostic": True,
        "source_prediction_file": str(args.source),
        "source_prediction_sha256": source_sha256,
        "source_adapter": source_metadata.get("adapter"),
        "test_split_read": False,
    }
    (args.output.parent / "b3_dish_numeric_calibration.json").write_text(
        json.dumps(frozen_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "dish_only_delta": aggregate["dish_only_delta"],
                      "coherent_mass_delta": aggregate["coherent_mass_delta"],
                      "full_validation_scales": full_val_scales,
                      "oof_predictions": str(oof_path),
                      "folds_improving_total_weight_pmae": sum(row["dish_only_delta"]["total_weight_g_PMAE_pp"] < 0 for row in fold_results),
                      "folds_improving_calories_pmae": sum(row["dish_only_delta"]["total_calories_kcal_PMAE_pp"] < 0 for row in fold_results)}, indent=2))


if __name__ == "__main__":
    main()
