"""Decompose B4 ingredient-mass error into matched, missed, and false-positive items."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import load_split


PREDICTIONS = {
    "class_scale_v2": PROJECT / "outputs/b4_validation_diagnostics_v2/class_scale_v2/val_predictions.jsonl",
    "global_scale_v2": PROJECT / "outputs/b4_validation_diagnostics_v2/global_scale_v2/val_predictions.jsonl",
    "pos_weight_raw": PROJECT / "outputs/b4_validation_diagnostics_v2/pos_weight_raw/val_predictions.jsonl",
}


def _load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _corr(xs, ys):
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 2:
        return None
    mx = sum(x for x, _ in pairs) / len(pairs)
    my = sum(y for _, y in pairs) / len(pairs)
    numerator = sum((x - mx) * (y - my) for x, y in pairs)
    denom = math.sqrt(sum((x - mx) ** 2 for x, _ in pairs) * sum((y - my) ** 2 for _, y in pairs))
    return numerator / denom if denom else None


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = rank
        i = j
    return ranks


def _empty_group():
    return {"n": 0, "abs_sum": 0.0, "sq_sum": 0.0, "abs_values": [], "sq_values": []}


def _add(group, error):
    group["n"] += 1
    group["abs_sum"] += abs(error)
    group["sq_sum"] += error * error
    group["abs_values"].append(abs(error))
    group["sq_values"].append(error * error)


def _finalize(group, denominator_abs, denominator_sq):
    n = group["n"]
    return {"pairs": n, "mae_g": group["abs_sum"] / max(1, n),
            "mse_g2": group["sq_sum"] / max(1, n),
            "share_of_total_absolute_error": group["abs_sum"] / denominator_abs if denominator_abs else 0.0,
            "share_of_total_squared_error": group["sq_sum"] / denominator_sq if denominator_sq else 0.0,
            "absolute_error_p90_g": _quantile(group["abs_values"], 0.9),
            "absolute_error_p99_g": _quantile(group["abs_values"], 0.99)}


def _quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def analyze(rows, train_counts):
    confusion = Counter()
    groups = {name: _empty_group() for name in ("matched_true_positive", "missed_false_negative", "false_positive")}
    dish_f1, matched_mae = [], []
    freq_groups = {label: {name: _empty_group() for name in groups}
                   for label in ("rare_lt10", "medium_10_49", "head_ge50")}
    total_abs = total_sq = 0.0
    matched_dish_count = 0
    per_dish = []

    for row in rows:
        pred = defaultdict(float)
        target = defaultdict(float)
        for item in row["prediction"].get("items", []):
            try:
                weight = float(item.get("weight_g", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if math.isfinite(weight):
                pred[item["name"]] += weight
        for item in row["target"].get("items", []):
            target[item["name"]] += float(item["weight_g"])

        pnames, tnames = set(pred), set(target)
        tp, fp, fn = pnames & tnames, pnames - tnames, tnames - pnames
        confusion.update({"tp": len(tp), "fp": len(fp), "fn": len(fn)})
        precision = len(tp) / max(1, len(tp) + len(fp))
        recall = len(tp) / max(1, len(tp) + len(fn))
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        dish_errors = []
        for name in tp:
            error = pred[name] - target[name]
            _add(groups["matched_true_positive"], error)
            dish_errors.append(abs(error))
            count = train_counts.get(name, 0)
            label = "rare_lt10" if count < 10 else "medium_10_49" if count < 50 else "head_ge50"
            _add(freq_groups[label]["matched_true_positive"], error)
        for name in fn:
            _add(groups["missed_false_negative"], -target[name])
            count = train_counts.get(name, 0)
            label = "rare_lt10" if count < 10 else "medium_10_49" if count < 50 else "head_ge50"
            _add(freq_groups[label]["missed_false_negative"], -target[name])
        for name in fp:
            _add(groups["false_positive"], pred[name])
            count = train_counts.get(name, 0)
            label = "rare_lt10" if count < 10 else "medium_10_49" if count < 50 else "head_ge50"
            _add(freq_groups[label]["false_positive"], pred[name])
        dish_errors.extend(target[name] for name in fn)
        dish_errors.extend(pred[name] for name in fp)
        if tp:
            matched_dish_count += 1
            dish_f1.append(f1)
            matched_mae.append(sum(abs(pred[name] - target[name]) for name in tp) / len(tp))
        per_dish.append({"dish_id": row["dish_id"], "ingredient_f1": f1,
                         "matched_item_mae_g": sum(abs(pred[name] - target[name]) for name in tp) / len(tp) if tp else None,
                         "matched_items": len(tp), "missed_items": len(fn), "false_positive_items": len(fp),
                         "matched_abs_error_g": sum(abs(pred[name] - target[name]) for name in tp),
                         "missed_weight_g": sum(target[name] for name in fn),
                         "false_positive_weight_g": sum(pred[name] for name in fp)})

    for group in groups.values():
        total_abs += group["abs_sum"]
        total_sq += group["sq_sum"]
    union_pairs = sum(group["n"] for group in groups.values())
    all_abs = sum(group["abs_sum"] for group in groups.values())
    all_sq = sum(group["sq_sum"] for group in groups.values())
    tp, fp, fn = confusion["tp"], confusion["fp"], confusion["fn"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    result = {
        "samples": len(rows), "ingredient_counts": dict(confusion),
        "ingredient_precision_micro": precision, "ingredient_recall_micro": recall,
        "ingredient_f1_micro": 2 * precision * recall / max(1e-12, precision + recall),
        "item_weight_union_pairs": union_pairs,
        "item_weight_union_mae_g": all_abs / max(1, union_pairs),
        "item_weight_union_mse_g2": all_sq / max(1, union_pairs),
        "error_decomposition": {name: _finalize(group, all_abs, all_sq) for name, group in groups.items()},
        "dish_level_relationship": {
            "dishes_with_at_least_one_matched_ingredient": matched_dish_count,
            "pearson_r_ingredient_f1_vs_matched_item_mae": _corr(dish_f1, matched_mae),
            "spearman_r_ingredient_f1_vs_matched_item_mae": _corr(_ranks(dish_f1), _ranks(matched_mae)) if len(dish_f1) > 1 else None,
            "interpretation_scope": "Only dishes with at least one exactly matched ingredient; sample-level correlation is descriptive and not causal.",
        },
        "frequency_group_error_decomposition": {
            group: {kind: _finalize(values, all_abs, all_sq) for kind, values in kinds.items()}
            for group, kinds in freq_groups.items()
        },
        "per_dish": per_dish,
        "highest_error_dishes": sorted(per_dish, key=lambda row: row["matched_abs_error_g"] + row["missed_weight_g"] + row["false_positive_weight_g"], reverse=True)[:20],
        "definition": "Exact ingredient-name matching; duplicate predictions/targets sum their weights. Each per-dish union name contributes one error pair. Matched=predicted minus target weight; missed=0 minus target weight; false positive=predicted minus 0. Therefore FN/FP are classification errors represented as full missing/extra mass in the same union metric.",
    }
    return result


def run(args):
    checkpoint = __import__("torch").load(args.checkpoint, map_location="cpu", weights_only=False)
    annotations_dir = Path(checkpoint["config"]["paths"]["annotations_dir"])
    train = load_split(annotations_dir, "train")
    train_counts = Counter(name for row in train for name in {item["name"] for item in row["target"]["items"]})
    prediction_files = dict(PREDICTIONS)
    if args.prediction:
        prediction_files = {}
        for specification in args.prediction:
            if "=" not in specification:
                raise ValueError("--prediction must use LABEL=PATH")
            label, path = specification.split("=", 1)
            if not label or label in prediction_files:
                raise ValueError(f"Invalid or duplicate prediction label: {label!r}")
            prediction_files[label] = Path(path)
    result = {"split": "validation", "training_frequency_source": "teacher training split only",
              "models": {label: analyze(_load(path), train_counts) for label, path in prediction_files.items()}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "summary.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = args.output_dir / "per_dish.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        import csv
        fields = ["model", "dish_id", "ingredient_f1", "matched_item_mae_g", "matched_items",
                  "missed_items", "false_positive_items", "matched_abs_error_g", "missed_weight_g",
                  "false_positive_weight_g"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, pred_path in prediction_files.items():
            for row in result["models"][label]["per_dish"]:
                writer.writerow({"model": label, **row})
    print(json.dumps({label: {"ingredient_f1": model["ingredient_f1_micro"],
                               "union_item_mae": model["item_weight_union_mae_g"],
                               "decomposition": model["error_decomposition"],
                               "relationship": model["dish_level_relationship"]}
                      for label, model in result["models"].items()}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/b4_nutrition5k_student/best.pt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/b4_error_decomposition")
    parser.add_argument("--prediction", action="append", default=None,
                        help="Optional LABEL=PATH pair; repeat to analyze a specific comparison set.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
