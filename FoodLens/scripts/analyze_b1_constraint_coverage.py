"""Audit train-derived B1 numeric caps against fixed train/validation labels only."""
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


def _runs(value: float) -> int:
    rendered = f"{float(value):.1f}"
    return max((len(m.group()) for part in re.findall(r"\d+", rendered)
                for m in re.finditer(r"(\d)\1*", part)), default=0)


def _q(values, fraction):
    values = sorted(float(value) for value in values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lo, hi = int(position), int(position) + (position % 1 > 0)
    return values[lo] if lo == hi else values[lo] * (hi - position) + values[hi] * (position - lo)


def run(args):
    checkpoint = torch_load(args.checkpoint)
    config = checkpoint["config"]
    ann = Path(config["paths"]["annotations_dir"])
    train = load_split(ann, "train")
    val = load_split(ann, "val")

    train_values = defaultdict(list)
    val_values = defaultdict(list)
    train_max_items = val_max_items = 0
    for rows, store, is_val in ((train, train_values, False), (val, val_values, True)):
        for row in rows:
            weights = defaultdict(float)
            for item in row["target"]["items"]:
                weights[item["name"]] += max(0.0, float(item["weight_g"]))
            store["item_weight_g"].extend(weights.values())
            if is_val:
                val_max_items = max(val_max_items, len(weights))
            else:
                train_max_items = max(train_max_items, len(weights))
            for field in NUTRITION_FIELDS:
                store[field].append(float(row["target"][field]))

    maxima = {field: max(values, default=0.0) for field, values in train_values.items()}
    caps = {field: 2.0 * value for field, value in maxima.items()}
    runs_limit = max((_runs(value) for values in train_values.values() for value in values), default=0)
    audits = {}
    for field, values in val_values.items():
        cap = caps[field]
        train_max = maxima[field]
        over_train = [value for value in values if value > train_max + 1e-9]
        over_cap = [value for value in values if value > cap + 1e-9]
        audits[field] = {
            "validation_value_count": len(values),
            "train_max": train_max, "constraint_cap_2x_train_max": cap,
            "val_values_above_train_max": len(over_train),
            "val_values_above_train_max_rate": len(over_train) / max(1, len(values)),
            "val_values_above_cap": len(over_cap),
            "val_values_above_cap_rate": len(over_cap) / max(1, len(values)),
            "validation_max": max(values, default=None),
            "validation_p99": _q(values, 0.99),
            "max_validation_to_train_max_ratio": max(values, default=0.0) / train_max if train_max else None,
            "largest_values": sorted(values, reverse=True)[:10],
        }

    result = {
        "split": "train+validation only", "training_samples": len(train), "validation_samples": len(val),
        "constraint_source": "Training split only; item weights aggregated by exact ingredient name within each dish; numeric caps are 2x train maximum.",
        "item_count_constraint": {
            "train_max_unique_items": train_max_items,
            "constraint_max_unique_items": train_max_items,
            "validation_max_unique_items": val_max_items,
            "validation_dishes_over_constraint": sum(
                len({item["name"] for item in row["target"]["items"]}) > train_max_items for row in val),
        },
        "max_consecutive_same_digit_constraint": {
            "train_max_run": runs_limit,
            "validation_numeric_values_over_train_run": sum(
                _runs(value) > runs_limit for values in val_values.values() for value in values),
            "validation_numeric_value_count": sum(len(values) for values in val_values.values()),
        },
        "fields": audits,
        "interpretation": "Values above the train maximum but below the 2x cap are legitimate validation tail values accommodated by the current numeric bound; values beyond the cap would be at risk of being disallowed.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "fields": audits,
                      "digit_run_audit": result["max_consecutive_same_digit_constraint"]},
                     ensure_ascii=False, indent=2))


def torch_load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/b1_nutrition5k_student_continue30/best.pt")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/b1_numeric_audit/constraint_coverage.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
