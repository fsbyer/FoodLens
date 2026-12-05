"""Five-fold OOF scale-calibration diagnostic for B1 dish-level numbers (val only)."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS
from scripts.diagnose_b3_scale_calibration import fit_scales, read_jsonl, summary

SOURCE = ROOT / "outputs/b1_constrained_decoding/train_stat_numeric_constrained/val_predictions.jsonl"
OUT = ROOT / "outputs/b1_scale_calibration_diagnostic"
FOLDS = 5
SEED = 20261203
CALIBRATED_FIELDS = ("total_weight_g", "total_calories_kcal")


def apply_selected_fields(prediction, scales):
    corrected = dict(prediction)
    corrected["items"] = prediction.get("items", [])
    for field in CALIBRATED_FIELDS:
        corrected[field] = round(float(prediction[field]) * scales[field], 1)
    return corrected


def residual_diagnostics(predictions, records):
    result = {}
    for field in NUTRITION_FIELDS:
        residuals = [float(prediction[field]) - float(row["target"][field])
                     for prediction, row in zip(predictions, records)]
        absolute = sorted(abs(value) for value in residuals)
        def quantile(q):
            return absolute[min(len(absolute) - 1, math.ceil(q * len(absolute)) - 1)]
        mse = sum(value * value for value in residuals) / len(residuals)
        mean_signed = sum(residuals) / len(residuals)
        result[field] = {
            "mean_signed_error": mean_signed,
            "median_absolute_error": quantile(0.5), "p90_absolute_error": quantile(0.9),
            "p99_absolute_error": quantile(0.99), "max_absolute_error": max(absolute),
            "mae": sum(absolute) / len(absolute), "mse": mse,
            "mean_bias_squared_share_of_mse": mean_signed * mean_signed / max(1e-12, mse),
            "positive_error_fraction": sum(value > 0 for value in residuals) / len(residuals),
        }
    return result


def main():
    records = read_jsonl(SOURCE)
    if len(records) != 414:
        raise ValueError(f"Expected 414 validation predictions, found {len(records)}")
    vocab_payload = json.loads((ROOT / "data/processed/nutrition5k_student/ingredient_vocab.json")
                              .read_text(encoding="utf-8"))
    vocab = set(vocab_payload["to_id"])
    order = list(range(len(records)))
    random.Random(SEED).shuffle(order)
    fold_ids = [order[index::FOLDS] for index in range(FOLDS)]
    oof = [None] * len(records)
    fold_rows, scale_rows = [], []
    for fold, heldout in enumerate(fold_ids, start=1):
        fit_indices = sorted(set(range(len(records))) - set(heldout))
        scales = fit_scales(fit_indices, records)
        scale_rows.append({"fold": fold, "fit_rows": len(fit_indices),
                           **{field: scales[field] for field in CALIBRATED_FIELDS}})
        rows = [records[index] for index in heldout]
        raw = [row["prediction"] for row in rows]
        corrected = [apply_selected_fields(prediction, scales) for prediction in raw]
        fold_rows.append({"fold": fold, "baseline": summary(raw, rows, vocab),
                          "calibrated": summary(corrected, rows, vocab)})
        for index, prediction in zip(heldout, corrected):
            oof[index] = prediction
    raw_all = [row["prediction"] for row in records]
    baseline, calibrated = summary(raw_all, records, vocab), summary(oof, records, vocab)
    full_validation_scales = fit_scales(range(len(records)), records)
    result = {
        "source": str(SOURCE.relative_to(ROOT)),
        "split": "validation only; five-fold out-of-fold calibration",
        "calibration": "per-field aggregate target sum / prediction sum, fitted on the other four folds",
        "calibrated_fields": list(CALIBRATED_FIELDS),
        "full_validation_scales_for_frozen_candidate": {
            field: full_validation_scales[field] for field in CALIBRATED_FIELDS},
        "items_and_other_dish_fields_unchanged": ["items", *[field for field in NUTRITION_FIELDS
                                                               if field not in CALIBRATED_FIELDS]],
        "seed": SEED, "fold_scales": scale_rows,
        "baseline_oof_comparison": baseline, "calibrated_oof_comparison": calibrated,
        "baseline_residual_diagnostics": residual_diagnostics(raw_all, records),
        "calibrated_residual_diagnostics": residual_diagnostics(oof, records),
        "fold_results": fold_rows,
        "delta": {
            "dish_mae": {field: calibrated["dish_mae"][field] - baseline["dish_mae"][field]
                         for field in NUTRITION_FIELDS},
            "dish_mse": {field: calibrated["dish_mse"][field] - baseline["dish_mse"][field]
                         for field in NUTRITION_FIELDS},
            "PMAE_percentage_points": {field: calibrated["dish_PMAE_percent"][field] -
                                       baseline["dish_PMAE_percent"][field]
                                       for field in NUTRITION_FIELDS},
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    with (OUT / "val_predictions_oof.jsonl").open("w", encoding="utf-8") as stream:
        for row, prediction in zip(records, oof):
            saved = dict(row)
            saved["prediction"] = prediction
            saved["numeric_calibration"] = "5-fold OOF validation; total weight and calories only"
            stream.write(json.dumps(saved, ensure_ascii=False) + "\n")
    candidate = {
        "version": 1, "source_split": "validation", "source_samples": len(records),
        "method": "per-field aggregate target_sum / prediction_sum",
        "applies_to": list(CALIBRATED_FIELDS),
        "scales": {field: full_validation_scales[field] for field in CALIBRATED_FIELDS},
        "evidence": "5-fold OOF calibration improved MAE/MSE for both fields; it did not improve per-sample median absolute error",
        "fit_on_full_validation_after_oof_diagnostic": True,
        "test_split_read": False,
    }
    (OUT / "dish_numeric_calibration_candidate.json").write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "baseline": baseline, "calibrated": calibrated,
                      "delta": result["delta"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
