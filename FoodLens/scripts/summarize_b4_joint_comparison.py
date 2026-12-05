"""Create one comparable B4 validation table from uniformly threshold-scanned outputs."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, build_ingredient_vocab, load_split
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from scripts.diagnose_b3_scale_calibration import read_jsonl
from scripts.summarize_task2_midterm import fixed_mass_metrics

SOURCE = ROOT / "outputs/b4_joint_uniform_thresholds"
LABELS = ("b4_base", "b4_global_scale", "b4_classweighted_l1", "b4_classweighted_l2",
          "b4_classweighted_l4", "b4_mass_aware", "b4_joint")


def dish_pmae(predictions, records):
    values = {}
    for field in NUTRITION_FIELDS:
        numerator = sum(abs(float(pred[field]) - float(row["target"][field]))
                        for pred, row in zip(predictions, records))
        denominator = sum(float(row["target"][field]) for row in records)
        values[field] = 100.0 * numerator / max(1e-12, denominator)
    return values


def main():
    train_rows = load_split(ROOT.parent / "annotations", "train")
    val_rows = load_split(ROOT.parent / "annotations", "val")
    vocab = build_ingredient_vocab(train_rows)
    rows, table = [], []
    for label in LABELS:
        folder = SOURCE / label
        predictions_jsonl = read_jsonl(folder / "val_predictions.jsonl")
        predictions = [row["prediction"] for row in predictions_jsonl]
        if len(predictions) != len(val_rows) or any(
                predrow["dish_id"] != valrow["dish_id"]
                for predrow, valrow in zip(predictions_jsonl, val_rows)):
            raise ValueError(f"Validation prediction ordering/coverage mismatch for {label}")
        targets = [{"dish_id": row["dish_id"], "target": row["target"]} for row in val_rows]
        metrics = evaluate_nutrition_predictions(predictions, targets)
        fixed = fixed_mass_metrics(predictions, targets, set(vocab))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        recorded = summary["metrics"]
        result = {"label": label, "threshold": summary["selected_threshold"],
                  "threshold_rule": summary["threshold_rule"],
                  "json_valid_rate": metrics["json_valid_rate"],
                  "schema_compliance_rate": metrics["schema_compliance_rate"],
                  "ingredient_precision": metrics["ingredient_precision"],
                  "ingredient_recall": metrics["ingredient_recall"],
                  "ingredient_f1": metrics["ingredient_f1"],
                  "quality_weighted_recall": fixed["quality_weighted_recall"],
                  "union_item_weight_mae_g": fixed["union_item_weight_mae_g"],
                  "union_item_weight_mse_g2": fixed["union_item_weight_mse_g2"],
                  "fixed_item_weight_mae_g": fixed["fixed_item_weight_mae_g"],
                  "fixed_item_weight_mse_g2": fixed["fixed_item_weight_mse_g2"],
                  "missed_ingredient_weight_g": fixed["missed_ingredient_weight_g"],
                  "false_positive_weight_g": fixed["false_positive_weight_g"],
                  "matched_ingredient_weight_abs_error_g": fixed["matched_ingredient_weight_abs_error_g"],
                  "missed_abs_error_share": fixed["missed_abs_error_share"],
                  "false_positive_abs_error_share": fixed["false_positive_abs_error_share"],
                  "matched_abs_error_share": fixed["matched_abs_error_share"],
                  "dish_mae": metrics["dish_mae"], "dish_mse": metrics["dish_mse"],
                  "dish_PMAE_percent": dish_pmae(predictions, val_rows),
                  "text_metrics": {key: value for key, value in recorded.items()
                                   if key in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4",
                                              "METEOR", "ROUGE-L", "CIDEr-D")},
                  "samples": len(predictions)}
        rows.append(result)
        table.append({"model": label, "threshold": result["threshold"],
                      **{key: result[key] for key in (
                          "ingredient_precision", "ingredient_recall", "ingredient_f1",
                          "quality_weighted_recall", "union_item_weight_mae_g", "union_item_weight_mse_g2",
                          "fixed_item_weight_mae_g", "fixed_item_weight_mse_g2",
                          "missed_ingredient_weight_g", "false_positive_weight_g",
                          "matched_ingredient_weight_abs_error_g", "json_valid_rate", "schema_compliance_rate")},
                      **{f"{field}_MAE": result["dish_mae"][field] for field in NUTRITION_FIELDS},
                      **{f"{field}_MSE": result["dish_mse"][field] for field in NUTRITION_FIELDS},
                      **{f"{field}_PMAE_pct": result["dish_PMAE_percent"][field] for field in NUTRITION_FIELDS},
                      **result["text_metrics"]})
    out_json = SOURCE / "comparison.json"
    out_csv = SOURCE / "comparison.csv"
    out_json.write_text(json.dumps({"split": "validation", "samples": len(val_rows),
                                   "threshold_protocol": "all thresholds 0.05..0.90 in 0.025 steps; maximize micro ingredient F1, ties nearest 0.5",
                                   "metrics": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    print(json.dumps({"comparison_json": str(out_json), "comparison_csv": str(out_csv),
                      "metrics": [{key: row[key] for key in (
                          "label", "threshold", "ingredient_f1", "quality_weighted_recall",
                          "union_item_weight_mae_g", "union_item_weight_mse_g2",
                          "fixed_item_weight_mae_g", "false_positive_weight_g",
                          "missed_ingredient_weight_g", "dish_mae", "dish_mse", "dish_PMAE_percent")}
                                  for row in rows]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
