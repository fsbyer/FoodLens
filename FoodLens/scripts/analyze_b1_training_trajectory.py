"""Summarize B1 validation CE/task-metric alignment and constrained-decoding cases."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions, strict_json_loads
from foodlens.datasets.nutrition5k import NUTRITION_FIELDS

OUT = ROOT / "outputs" / "b1_constrained_decoding"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return ranks


def corr(a: np.ndarray, b: np.ndarray) -> float | None:
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if len(a) < 3:
        return None
    # Pearson correlation is invariant to positive rescaling. Scale first to avoid
    # overflow from the extreme raw MSE values in unconstrained outputs.
    a = a / max(float(np.max(np.abs(a))), 1.0)
    b = b / max(float(np.max(np.abs(b))), 1.0)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def numeric_array(values) -> np.ndarray:
    return np.asarray([np.nan if value is None else float(value) for value in values], dtype=float)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(child) for key, child in value.items()}
    if isinstance(value, list):
        return [json_safe(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _number_or_zero(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _stable_log10_mse(errors: list[float]) -> float:
    if not errors:
        return float("nan")
    max_float = float.fromhex("0x1.fffffffffffffp+1023")
    errors = [max_float if not math.isfinite(e) else abs(e) for e in errors]
    scale = max(errors)
    if scale == 0:
        return -323.0
    mean_scaled_square = math.fsum((min(e / scale, 1.0) ** 2) for e in errors) / len(errors)
    return 2.0 * math.log10(scale) + math.log10(max(mean_scaled_square, 1e-323))


def stable_log_mses(parsed: list[Any], targets: list[dict[str, Any]]) -> tuple[float, dict[str, float]]:
    dish_errors = {field: [] for field in NUTRITION_FIELDS}
    item_errors = []
    for prediction, row in zip(parsed, targets):
        prediction = prediction if isinstance(prediction, dict) else {}
        predicted_weights: dict[str, float] = {}
        for item in prediction.get("items", []) if isinstance(prediction.get("items", []), list) else []:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                continue
            name = item["name"]
            predicted_weights[name] = min(float.fromhex("0x1.fffffffffffffp+1023"),
                                          predicted_weights.get(name, 0.0) + _number_or_zero(item.get("weight_g", 0.0)))
        target_weights: dict[str, float] = {}
        for item in row["target"].get("items", []):
            target_weights[item["name"]] = target_weights.get(item["name"], 0.0) + float(item["weight_g"])
        for name in predicted_weights.keys() | target_weights.keys():
            diff = predicted_weights.get(name, 0.0) - target_weights.get(name, 0.0)
            item_errors.append(abs(diff) if math.isfinite(diff) else float.fromhex("0x1.fffffffffffffp+1023"))
        for field in NUTRITION_FIELDS:
            diff = _number_or_zero(prediction.get(field, 0.0)) - float(row["target"][field])
            dish_errors[field].append(abs(diff) if math.isfinite(diff) else float.fromhex("0x1.fffffffffffffp+1023"))
    return _stable_log10_mse(item_errors), {field: _stable_log10_mse(values) for field, values in dish_errors.items()}


def load_history() -> list[dict[str, Any]]:
    rows = []
    for path in (
        ROOT / "outputs" / "b1_nutrition5k_student" / "history.jsonl",
        ROOT / "outputs" / "b1_nutrition5k_student_continue30" / "history.jsonl",
    ):
        rows.extend(read_jsonl(path))
    # Initial and continuation run epoch indexes are contiguous, but keep the
    # higher validation CE quality record if any epoch was accidentally duplicated.
    by_epoch: dict[int, dict[str, Any]] = {}
    for row in rows:
        old = by_epoch.get(int(row["epoch"]))
        if old is None or row.get("val_token_ce", math.inf) < old.get("val_token_ce", math.inf):
            by_epoch[int(row["epoch"])] = row
    rows = [by_epoch[k] for k in sorted(by_epoch)]
    # Re-evaluate each saved validation prediction file with the current common
    # task metric implementation, so early epochs also contribute MSE and failure
    # rates instead of silently dropping them from CE/task-metric analysis.
    output_roots = [ROOT / "outputs" / "b1_nutrition5k_student",
                    ROOT / "outputs" / "b1_nutrition5k_student_continue30"]
    for row in rows:
        epoch = int(row["epoch"])
        pred_path = None
        for output_root in output_roots:
            candidate = output_root / "predictions" / row["run_id"] / f"epoch_{epoch:03d}" / "val_predictions.jsonl"
            if candidate.is_file():
                pred_path = candidate
                break
        if pred_path is None:
            continue
        predictions_file = read_jsonl(pred_path)
        parsed = []
        targets = []
        for sample in predictions_file:
            try:
                parsed.append(strict_json_loads(sample.get("prediction_text", "")))
            except (json.JSONDecodeError, TypeError, ValueError):
                parsed.append(None)
            targets.append({"dish_id": sample["dish_id"], "target": sample["target"]})
        row.update(evaluate_nutrition_predictions(parsed, targets))
        item_log_mse, dish_log_mse = stable_log_mses(parsed, targets)
        row["item_weight_log10_mse_g2"] = item_log_mse
        row["dish_log10_mse"] = dish_log_mse
        row["metrics_source"] = str(pred_path.relative_to(ROOT))
    return rows


def history_analysis() -> dict[str, Any]:
    rows = load_history()
    ce = numeric_array([r.get("val_token_ce", np.nan) for r in rows])
    metrics: dict[str, np.ndarray] = {
        "CIDEr-D": numeric_array([r.get("CIDEr-D", np.nan) for r in rows]),
        "ingredient_f1": numeric_array([r.get("ingredient_f1", np.nan) for r in rows]),
        "item_weight_mae_g": numeric_array([r.get("item_weight_mae_g", np.nan) for r in rows]),
        "item_weight_mse_g2": numeric_array([r.get("item_weight_mse_g2", np.nan) for r in rows]),
        "item_weight_log10_mse_g2": np.asarray([r.get("item_weight_log10_mse_g2", np.nan) for r in rows], dtype=float),
    }
    dish_fields = ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")
    for field in dish_fields:
        metrics[f"dish_mae.{field}"] = numeric_array([(r.get("dish_mae") or {}).get(field, np.nan) for r in rows])
        metrics[f"dish_mse.{field}"] = numeric_array([(r.get("dish_mse") or {}).get(field, np.nan) for r in rows])
        metrics[f"dish_log10_mse.{field}"] = numeric_array([(r.get("dish_log10_mse") or {}).get(field, np.nan) for r in rows])
    result = {}
    for name, values in metrics.items():
        valid_epochs = [int(rows[i]["epoch"]) for i in np.flatnonzero(np.isfinite(values))]
        result[name] = {
            "pearson_val_ce_raw_metric": corr(ce, values),
            "spearman_val_ce_raw_metric": corr(rankdata(ce), rankdata(values)),
            "epochs_with_finite_metric": int(np.isfinite(values).sum()),
            "finite_epochs": valid_epochs,
        }
    rows_out = [
        {
            "epoch": int(r["epoch"]),
            "val_token_ce": r.get("val_token_ce"),
            "CIDEr-D": r.get("CIDEr-D"),
            "ingredient_f1": r.get("ingredient_f1"),
            "item_weight_mae_g": r.get("item_weight_mae_g"),
            "item_weight_mse_g2": r.get("item_weight_mse_g2"),
            "item_weight_log10_mse_g2": r.get("item_weight_log10_mse_g2"),
            "dish_mae": r.get("dish_mae"),
            "dish_mse": r.get("dish_mse"),
            "dish_log10_mse": r.get("dish_log10_mse"),
        }
        for r in rows
    ]
    return {
        "split": "validation",
        "epochs": len(rows),
        "selection_metric": "val_token_ce",
        "warning": "Pearson values are sensitive to numeric outliers in unconstrained structured generation; Spearman is included as a rank-based diagnostic. Metrics are re-evaluated from every saved validation prediction using the common Nutrition5k metric function.",
        "correlations": result,
        "epoch_metrics": rows_out,
    }


def plot_history(analysis: dict[str, Any]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = analysis["epoch_metrics"]
    epochs = np.asarray([r["epoch"] for r in rows], dtype=int)
    ce = numeric_array([r["val_token_ce"] for r in rows])
    f1 = numeric_array([r["ingredient_f1"] for r in rows])
    item_log_mse = numeric_array([r.get("item_weight_log10_mse_g2", np.nan) for r in rows])
    weight_log_mse = numeric_array([((r.get("dish_log10_mse") or {}).get("total_weight_g", np.nan)) for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].plot(epochs, ce, marker="o", ms=3, color="#3b6fb6")
    axes[0].set(title="Validation token CE", xlabel="Epoch", ylabel="CE")
    axes[1].scatter(ce, f1, c=epochs, cmap="viridis", s=28)
    axes[1].set(title="CE vs ingredient F1 (all epochs)", xlabel="Validation token CE", ylabel="Ingredient F1")
    axes[2].scatter(ce[np.isfinite(item_log_mse)], item_log_mse[np.isfinite(item_log_mse)],
                    c=epochs[np.isfinite(item_log_mse)], cmap="viridis", s=28, label="item mass")
    valid = np.isfinite(weight_log_mse)
    axes[2].scatter(ce[valid], weight_log_mse[valid],
                    c=epochs[valid], cmap="plasma", marker="x", s=34, label="dish total weight")
    axes[2].set(title="CE vs log10(MSE)", xlabel="Validation token CE", ylabel="log10(MSE, native units)")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.22)
    fig.suptitle("B1 validation CE is not a complete task metric", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "b1_ce_task_metric_alignment.png", dpi=170)
    plt.close(fig)


def item_names(prediction: Any) -> list[str]:
    try:
        return [str(item["name"]).casefold() for item in prediction["items"]]
    except (TypeError, KeyError):
        return []


def paired_analysis() -> dict[str, Any]:
    modes = {
        name: {r["dish_id"]: r for r in read_jsonl(OUT / name / "val_predictions.jsonl")}
        for name in ("free_generation", "format_constrained", "train_stat_numeric_constrained")
    }
    ids = sorted(set.intersection(*(set(rows) for rows in modes.values())))
    fields = ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")
    cases = []
    for dish_id in ids:
        records = {name: modes[name][dish_id] for name in modes}
        target = records["free_generation"]["target"]
        errors = {}
        for mode, rec in records.items():
            pred = rec.get("prediction") or {}
            err = sum(abs(float(pred.get(f, 0)) - float(target.get(f, 0))) for f in fields)
            errors[mode] = err
        true_names = set(item_names(target))
        name_sets = {mode: set(item_names(rec.get("prediction"))) for mode, rec in records.items()}
        changes = {
            mode: {
                "added_correct": sorted(name_sets[mode] & true_names - name_sets["free_generation"]),
                "removed_correct": sorted(name_sets["free_generation"] & true_names - name_sets[mode]),
                "added_incorrect": sorted(name_sets[mode] - true_names - name_sets["free_generation"]),
                "removed_incorrect": sorted(name_sets["free_generation"] - true_names - name_sets[mode]),
            }
            for mode in ("format_constrained", "train_stat_numeric_constrained")
        }
        cases.append({
            "dish_id": dish_id,
            "target": target,
            "predictions": {mode: rec.get("prediction") for mode, rec in records.items()},
            "numeric_abs_error_sum_raw_units": errors,
            "numeric_constraint_delta_vs_free": errors["free_generation"] - errors["train_stat_numeric_constrained"],
            "ingredient_name_changes": changes,
        })
    improved = sorted(cases, key=lambda c: c["numeric_constraint_delta_vs_free"], reverse=True)[:5]
    worsened = sorted(cases, key=lambda c: c["numeric_constraint_delta_vs_free"])[:5]

    def ingredient_impact(left: str, right: str) -> dict[str, Any]:
        changed_sets = changed_lengths = correct_added = correct_removed = incorrect_added = 0
        for dish_id in ids:
            left_prediction = modes[left][dish_id].get("prediction") or {}
            right_prediction = modes[right][dish_id].get("prediction") or {}
            target = modes[right][dish_id]["target"]
            left_names = set(item_names(left_prediction))
            right_names = set(item_names(right_prediction))
            target_names = set(item_names(target))
            changed_sets += left_names != right_names
            changed_lengths += len(left_prediction.get("items", [])) != len(right_prediction.get("items", []))
            correct_added += len((right_names & target_names) - left_names)
            correct_removed += len((left_names & target_names) - right_names)
            incorrect_added += len((right_names - left_names) - target_names)
        return {
            "left_method": left,
            "right_method": right,
            "ingredient_set_changed_samples": changed_sets,
            "ingredient_set_changed_fraction": changed_sets / max(1, len(ids)),
            "item_list_length_changed_samples": changed_lengths,
            "correct_ingredient_names_added": correct_added,
            "correct_ingredient_names_removed": correct_removed,
            "incorrect_ingredient_names_added": incorrect_added,
        }

    return {
        "split": "validation",
        "samples": len(ids),
        "selection_rule": "Top 5 and bottom 5 paired cases by change in the unweighted sum of absolute errors across five dish-level fields; illustrative only, not model selection.",
        "ingredient_content_impact": [
            ingredient_impact("free_generation", "format_constrained"),
            ingredient_impact("format_constrained", "train_stat_numeric_constrained"),
        ],
        "largest_numeric_error_improvements": improved,
        "largest_numeric_error_regressions": worsened,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    history = history_analysis()
    paired = paired_analysis()
    (OUT / "b1_ce_task_metric_alignment.json").write_text(json.dumps(json_safe(history), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (OUT / "paired_examples.json").write_text(json.dumps(json_safe(paired), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    plot_history(history)
    print(json.dumps({
        "history_epochs": history["epochs"],
        "correlations": history["correlations"],
        "paired_samples": paired["samples"],
        "paired_examples_saved": ["largest_numeric_error_improvements", "largest_numeric_error_regressions"],
    }, indent=2))


if __name__ == "__main__":
    main()
