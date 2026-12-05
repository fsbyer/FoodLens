"""Apply the frozen validation-fitted B3 dish-field calibration to prediction JSONL."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--calibration-json", type=Path,
                        default=Path("outputs/task2_final_acceptance/b3_continuation_final/e4_calibration/b3_dish_numeric_calibration.json"))
    parser.add_argument("--freeze-config", type=Path,
                        default=ROOT / "configs/nutrition5k_final_test_freeze.json")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confirm-test", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_test:
        parser.error("Applying the frozen calibration to test outputs requires --confirm-test")
    payload = json.loads(args.calibration_json.read_text(encoding="utf-8"))
    if payload.get("source_split") != "validation" or payload.get("test_split_read") is not False:
        raise ValueError("Expected a frozen validation-only B3 calibration file")
    scales = payload["scales"]
    if any(not math.isfinite(float(scales[field])) or float(scales[field]) <= 0 for field in NUTRITION_FIELDS):
        raise ValueError("Calibration scales must be finite and positive")
    freeze = json.loads(args.freeze_config.read_text(encoding="utf-8"))
    frozen_calibration = freeze["models"]["B3-E4-Calibrated"]["scales"]
    if any(float(scales[field]) != float(frozen_calibration[field]) for field in NUTRITION_FIELDS):
        raise ValueError("Calibration coefficients differ from the frozen B3-E4 calibration")
    rows = [json.loads(line) for line in args.input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row.get("dish_id") for row in rows]
    if any(not isinstance(dish_id, str) or not dish_id for dish_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("B3 calibration input contains missing or duplicate sample IDs")
    if args.split == "test":
        expected = freeze["test_split"]
        digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        if len(ids) != expected["expected_samples"] or digest != expected["id_order_sha256"]:
            raise ValueError("B3 calibration input IDs differ from the frozen test split")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    valid = invalid = 0
    with args.output_jsonl.open("w", encoding="utf-8") as stream:
        for row in rows:
            original = row.get("prediction")
            if isinstance(original, dict):
                prediction = dict(original)
                row["prediction_before_numeric_calibration"] = original
                for field in NUTRITION_FIELDS:
                    try:
                        value = float(prediction[field])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        prediction[field] = round(value * float(scales[field]), 1)
                row["prediction"] = prediction
                row["prediction_json"] = json.dumps(prediction, ensure_ascii=False, separators=(",", ":"))
                row["numeric_calibration"] = {
                    "calibration_file": str(args.calibration_json),
                    "source_split": "validation",
                    "dish_fields_only": True,
                    "item_weights_unchanged": True,
                }
                valid += 1
            else:
                invalid += 1
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"input_jsonl": str(args.input_jsonl), "output_jsonl": str(args.output_jsonl),
               "calibration_json": str(args.calibration_json), "samples": len(rows),
               "split": args.split, "test_confirmed": bool(args.confirm_test),
               "calibrated_object_predictions": valid, "non_object_predictions_preserved": invalid,
               "scales": {field: scales[field] for field in NUTRITION_FIELDS},
               "raw_input_untouched": True}
    summary_path = args.output_jsonl.with_name(args.output_jsonl.stem + "_calibration_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
