"""Describe B1 numeric extremes on selected validation checkpoints; never clip outputs."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, load_split
from foodlens.evaluation.nutrition_metrics import (_schema_compliant, evaluate_nutrition_predictions,
                                                  strict_json_loads)
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics


REPEATED_DIGIT = re.compile(r"(?<!\d)(\d)\1{4,}(?!\d)")


def _numeric_values(value, prefix=""):
    output = []
    if isinstance(value, dict):
        for key, child in value.items():
            output.extend(_numeric_values(child, f"{prefix}.{key}" if prefix else key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            output.extend(_numeric_values(child, f"{prefix}[{index}]"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        output.append((prefix, float(value)))
    return output


def _selected_predictions(checkpoint_path: Path):
    checkpoint = __import__("torch").load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    out_dir = config["paths"]["output_dir"]
    history_path = out_dir / "history.jsonl"
    rows = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
    epoch = int(checkpoint["epoch"])
    matching = [row for row in rows if int(row["epoch"]) == epoch]
    if not matching:
        raise ValueError(f"No history row for checkpoint epoch {epoch}: {history_path}")
    selected = matching[-1]
    prediction_path = out_dir / "predictions" / selected["run_id"] / f"epoch_{epoch:03d}" / "val_predictions.jsonl"
    predictions = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines() if line]
    return checkpoint, selected, prediction_path, predictions


def audit(label, checkpoint_path):
    checkpoint, history, prediction_path, predictions = _selected_predictions(checkpoint_path)
    config = checkpoint["config"]
    train = load_split(config["paths"]["annotations_dir"], "train")
    maxima = defaultdict(float)
    for row in train:
        for field in NUTRITION_FIELDS:
            maxima[field] = max(maxima[field], float(row["target"][field]))
        for item in row["target"]["items"]:
            maxima["item_weight_g"] = max(maxima["item_weight_g"], float(item["weight_g"]))

    invalid = schema_failures = 0
    repeated_numeric = 0
    nonfinite = negative = zero = extreme = 0
    extreme_by_field = defaultdict(int)
    examples = []
    value_counts = defaultdict(int)
    for row in predictions:
        raw = row.get("prediction_text", "")
        try:
            prediction = strict_json_loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            prediction = None
        invalid += prediction is None
        schema_failures += not _schema_compliant(prediction)
        repeated = REPEATED_DIGIT.findall(raw)
        repeated_numeric += bool(repeated)
        bad = []
        for field, value in _numeric_values(prediction):
            leaf = field.split(".")[-1].split("[")[0]
            stat_field = "item_weight_g" if leaf == "weight_g" else leaf
            value_counts[field] += 1
            if not (float("-inf") < value < float("inf")):
                nonfinite += 1
                bad.append({"field": field, "value": str(value), "type": "nonfinite"})
                continue
            if value < 0:
                negative += 1
                bad.append({"field": field, "value": value, "type": "negative"})
            elif value == 0:
                zero += 1
            limit = maxima.get(stat_field, 0.0) * 10.0
            if value > max(1000.0, limit):
                extreme += 1
                extreme_by_field[stat_field] += 1
                bad.append({"field": field, "value": value, "train_max": maxima.get(stat_field),
                            "type": "over_10x_train_max_or_1000"})
        if (prediction is None or not _schema_compliant(prediction) or bad or repeated) and len(examples) < 50:
            examples.append({"dish_id": row["dish_id"], "prediction_text": raw[:1200],
                             "repeated_digit_pattern": bool(repeated), "issues": bad,
                             "target": row.get("target")})
    target_rows = [{"dish_id": row["dish_id"], "target": row["target"]} for row in predictions]
    raw_texts = [row.get("prediction_text", "") for row in predictions]
    parsed_outputs = []
    for raw in raw_texts:
        try:
            parsed_outputs.append(strict_json_loads(raw))
        except (json.JSONDecodeError, TypeError, ValueError):
            parsed_outputs.append(None)
    uniform_metrics = evaluate_nutrition_predictions(parsed_outputs, target_rows)
    uniform_metrics.update(compute_structured_text_metrics(parsed_outputs, target_rows, raw_texts))
    return {"label": label, "checkpoint": str(checkpoint_path.resolve()),
            "selection_metric": "validation token CE", "selected_epoch": int(checkpoint["epoch"]),
            "val_token_ce": history.get("val_token_ce"), "val_samples": len(predictions),
            "invalid_json_count": invalid, "schema_failure_count": schema_failures,
            "samples_with_repeated_digit_runs_ge_5": repeated_numeric,
            "generated_numeric_value_counts": {"negative": negative, "zero": zero,
                                                "nonfinite": nonfinite, "extreme": extreme},
            "extreme_numeric_counts_by_field": dict(extreme_by_field),
            "train_maxima": dict(maxima), "validation_metrics": uniform_metrics,
            "predictions_file": str(prediction_path.resolve()), "typical_examples": examples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path,
                        default=PROJECT / "checkpoints/b1_nutrition5k_student/best.pt")
    parser.add_argument("--continuation-checkpoint", type=Path,
                        default=PROJECT / "checkpoints/b1_nutrition5k_student_continue30/best.pt")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/b1_numeric_audit/summary.json")
    args = parser.parse_args()
    result = {"split": "val", "numeric_rule": "raw outputs; no clipping or constrained decoding",
              "matching_rule": "exact ingredient names; duplicate predicted/target names aggregated; compare union; missing and extra weights count as absolute error",
              "runs": [audit("B1-15epoch-base", args.base_checkpoint),
                       audit("B1-continued-best", args.continuation_checkpoint)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()),
                      "runs": [{"label": row["label"], "epoch": row["selected_epoch"],
                                "invalid_json_count": row["invalid_json_count"],
                                "extreme": row["generated_numeric_value_counts"]["extreme"],
                                "item_weight_mae_g": row["validation_metrics"].get("item_weight_mae_g"),
                                "item_weight_mse_g2": row["validation_metrics"].get("item_weight_mse_g2")}
                               for row in result["runs"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
