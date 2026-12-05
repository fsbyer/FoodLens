"""Write a train-only constant Nutrition5k baseline as prediction-only JSONL."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, load_split
from scripts.nutrition5k_index import load_image_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT.parent / "annotations")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/final_task2_test/predictions")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_test:
        parser.error("test baseline generation requires --confirm-test")
    train_rows = load_split(args.annotations_dir, "train")
    prediction_rows = load_image_index(args.annotations_dir, args.split)
    counts, mass_totals, mass_counts = Counter(), defaultdict(float), Counter()
    plate_counts = []
    dish_sums = {field: 0.0 for field in NUTRITION_FIELDS}
    for row in train_rows:
        by_name = defaultdict(float)
        for item in row["target"]["items"]:
            by_name[item["name"]] += max(0.0, float(item["weight_g"]))
        plate_counts.append(len(by_name))
        for name, mass in by_name.items():
            counts[name] += 1
            mass_totals[name] += mass
            mass_counts[name] += 1
        for field in NUTRITION_FIELDS:
            dish_sums[field] += max(0.0, float(row["target"][field]))
    n_items = max(1, round(sum(plate_counts) / len(plate_counts)))
    selected = sorted(counts, key=lambda name: (-counts[name], name))[:n_items]
    prediction = {"items": [{"name": name, "weight_g": round(mass_totals[name] / mass_counts[name], 1)}
                             for name in selected]}
    prediction.update({field: round(dish_sums[field] / len(train_rows), 1) for field in NUTRITION_FIELDS})
    out_dir = args.output_dir / "Train-Stats-Baseline" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for row in prediction_rows:
            stream.write(json.dumps({"dish_id": row["dish_id"], "image": row["image"],
                                     "prediction": prediction,
                                     "prediction_json": json.dumps(prediction, ensure_ascii=False,
                                                                    separators=(",", ":"))},
                                    ensure_ascii=False) + "\n")
    metadata = {"model": "Train-Stats-Baseline", "split": args.split,
                "samples": len(prediction_rows), "unique_ids": len({r['dish_id'] for r in prediction_rows}),
                "training_rows": len(train_rows), "source_split_for_all_statistics": "train",
                "selected_ingredient_count": n_items, "selected_ingredients": selected,
                "prediction": prediction, "prediction_file": str(path)}
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
