"""Evaluate train-only constant and frequency/mass baselines on Nutrition5k val."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, build_ingredient_vocab, load_split
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from foodlens.training.train_a1 import load_config


def compute_baseline(train_records, val_records):
    vocab = build_ingredient_vocab(train_records)
    presence = Counter()
    weights_by_class = defaultdict(list)
    counts_per_plate = []
    dish_sums = {field: 0.0 for field in NUTRITION_FIELDS}
    for row in train_records:
        plate_weights = defaultdict(float)
        for item in row["target"]["items"]:
            plate_weights[item["name"]] += max(0.0, float(item["weight_g"]))
        counts_per_plate.append(len(plate_weights))
        for name, weight in plate_weights.items():
            presence[name] += 1
            weights_by_class[name].append(weight)
        for field in NUTRITION_FIELDS:
            dish_sums[field] += max(0.0, float(row["target"][field]))
    dish_mean = {field: dish_sums[field] / len(train_records) for field in NUTRITION_FIELDS}
    class_mean_mass = {name: sum(values) / len(values) for name, values in weights_by_class.items()}
    predicted_count = max(1, round(sum(counts_per_plate) / len(counts_per_plate)))
    selected = sorted(vocab, key=lambda name: (-presence[name], name))[:predicted_count]
    predicted_items = [{"name": name, "weight_g": round(class_mean_mass[name], 1)} for name in selected]
    baseline_prediction = {"items": predicted_items,
                           **{field: round(value, 1) for field, value in dish_mean.items()}}
    predictions = [baseline_prediction for _ in val_records]
    metrics = evaluate_nutrition_predictions(predictions, val_records)
    metrics.update(compute_structured_text_metrics(predictions, val_records))
    return {"training_records": len(train_records), "validation_records": len(val_records),
            "ingredient_classes": len(vocab), "mean_unique_ingredients_per_train_plate":
                sum(counts_per_plate) / len(counts_per_plate),
            "fixed_predicted_ingredient_count": predicted_count,
            "selected_train_frequency_ingredients": selected,
            "train_mean_dish_values": dish_mean,
            "train_mean_mass_by_ingredient_g": class_mean_mass,
            "prediction": baseline_prediction, "metrics": metrics,
            "source_split_for_all_baseline_statistics": "train"}


def run(args):
    config = load_config(args.config)
    paths = config["paths"]
    train_records = load_split(paths["annotations_dir"], "train")
    val_records = load_split(paths["annotations_dir"], "val")
    summary = compute_baseline(train_records, val_records)
    out_dir = (args.output_dir.resolve() if args.output_dir is not None
               else paths["output_dir"] / "baselines")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    with (out_dir / "val_predictions.jsonl").open("w", encoding="utf-8") as stream:
        prediction_text = json.dumps(summary["prediction"], ensure_ascii=False, separators=(",", ":"))
        for row in val_records:
            stream.write(json.dumps({"dish_id": row["dish_id"], "image": row["image"],
                                     "prediction": summary["prediction"],
                                     "prediction_json": prediction_text, "target": row["target"]},
                                    ensure_ascii=False) + "\n")
    with (out_dir / "ingredient_mean_mass.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ingredient", "train_presence_count", "train_mean_weight_g"))
        presence = Counter()
        totals = defaultdict(float)
        counts = defaultdict(int)
        for row in train_records:
            masses = defaultdict(float)
            for item in row["target"]["items"]:
                masses[item["name"]] += max(0.0, float(item["weight_g"]))
            for name, mass in masses.items():
                presence[name] += 1
                totals[name] += mass
                counts[name] += 1
        for name in sorted(counts, key=lambda item: (-presence[item], item)):
            writer.writerow((name, presence[name], totals[name] / counts[name]))
    print(json.dumps({"output_dir": str(out_dir), "metrics": summary["metrics"],
                      "predicted_ingredients": summary["selected_train_frequency_ingredients"],
                      "train_mean_dish_values": summary["train_mean_dish_values"]},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/b4_nutrition5k_student.yaml"))
    parser.add_argument("--output-dir", type=Path,
                        help="Optional separate result directory; use it to preserve prior baseline artifacts.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
