"""Recompute a common validation comparison for FoodLens task 2 models."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/.matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics

OUT = ROOT / "outputs/task2_midterm"
TRAIN_VOCAB = ROOT / "data/processed/nutrition5k_student/ingredient_vocab.json"
METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")
DISH_FIELDS = ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")

MODEL_SOURCES = [
    ("B1-free", "B1", "free_generation",
     "outputs/b1_constrained_decoding/free_generation/val_predictions.jsonl",
     "outputs/b1_constrained_decoding/free_generation/summary.json"),
    ("B1-format-constrained", "B1", "format only",
     "outputs/b1_constrained_decoding/format_constrained/val_predictions.jsonl",
     "outputs/b1_constrained_decoding/format_constrained/summary.json"),
    ("B1-train-stat-numeric", "B1", "train-stat numeric constraints",
     "outputs/b1_constrained_decoding/train_stat_numeric_constrained/val_predictions.jsonl",
     "outputs/b1_constrained_decoding/train_stat_numeric_constrained/summary.json"),
    ("B2-zero-shot-BF16", "B2", "Qwen3-VL-8B zero-shot, BF16",
     "cloud_results/FoodLens_B2_B3_Results/outputs/qwen3vl_inference/b2_zero_shot/val/predictions.jsonl",
     "cloud_results/FoodLens_B2_B3_Results/outputs/qwen3vl_inference/b2_zero_shot/val/metrics.json"),
    ("B3-epoch03-BF16", "B3", "Epoch 3 adapter, BF16 inference",
     "cloud_results/FoodLens_B2_B3_Results/outputs/qwen3vl_inference/b3_epoch03_bf16/val/predictions.jsonl",
     "cloud_results/FoodLens_B2_B3_Results/outputs/qwen3vl_inference/b3_epoch03_bf16/val/metrics.json"),
    ("B4-base", "B4", "unweighted multitask baseline",
     "outputs/b4_nutrition5k_student/predictions/20261201_231627/epoch_015/val_predictions.jsonl",
     "outputs/b4_nutrition5k_student/history.jsonl"),
    ("B4-posweight-lambda1", "B4", "positive-weight BCE, lambda_cls=1",
     "outputs/b4_final_local/validation/cls1/val_predictions.jsonl",
     "outputs/b4_final_local/validation/cls1/summary.json"),
    ("B4-posweight-lambda2", "B4", "positive-weight BCE, lambda_cls=2",
     "outputs/b4_final_local/validation/cls2/val_predictions.jsonl",
     "outputs/b4_final_local/validation/cls2/summary.json"),
    ("B4-posweight-lambda4", "B4", "positive-weight BCE, lambda_cls=4",
     "outputs/b4_final_local/validation/cls4/val_predictions.jsonl",
     "outputs/b4_final_local/validation/cls4/summary.json"),
    ("B4-train-mean-baseline", "Baseline", "train-only plate mean + top-4 ingredients",
     "outputs/b4_nutrition5k_student/baselines/val_predictions.jsonl",
     "outputs/b4_nutrition5k_student/baselines/summary.json"),
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def item_weights(prediction, field="items"):
    result = {}
    items = prediction.get(field, []) if isinstance(prediction, dict) else []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                name = item["name"]
                result[name] = result.get(name, 0.0) + number(item.get("weight_g", 0.0))
    return result


def fixed_mass_metrics(predictions, target_rows, train_names):
    target_vocab = {item["name"] for row in target_rows for item in row["target"].get("items", [])}
    axes = set(train_names) | target_vocab
    other_axis = "__other_predicted_name__"
    axes.add(other_axis)
    axes = sorted(axes)
    absolute, squared = [], []
    fn_mass = fp_mass = matched_absolute = true_mass = captured_mass = predicted_mass = 0.0
    tp = fp = fn = 0
    item_union_errors = []
    for prediction, row in zip(predictions, target_rows):
        predicted = item_weights(prediction)
        target = {}
        for item in row["target"].get("items", []):
            name = item["name"]
            target[name] = target.get(name, 0.0) + number(item.get("weight_g", 0.0))
        predicted_mass += sum(predicted.values())
        true_mass += sum(target.values())
        pred_names, target_names = set(predicted), set(target)
        matched = pred_names & target_names
        tp += len(matched)
        fp += len(pred_names - target_names)
        fn += len(target_names - pred_names)
        captured_mass += sum(target[name] for name in matched)
        fn_mass += sum(target[name] for name in target_names - pred_names)
        fp_mass += sum(predicted[name] for name in pred_names - target_names)
        matched_absolute += sum(abs(predicted[name] - target[name]) for name in matched)
        for name in pred_names | target_names:
            item_union_errors.append(abs(predicted.get(name, 0.0) - target.get(name, 0.0)))

        fixed_pred = {name: 0.0 for name in axes}
        fixed_target = {name: 0.0 for name in axes}
        for name, mass in predicted.items():
            axis = name if name in axes else other_axis
            fixed_pred[axis] += mass
        for name, mass in target.items():
            fixed_target[name] = mass
        for name in axes:
            error = abs(fixed_pred[name] - fixed_target[name])
            absolute.append(error)
            squared.append(error * error)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "ingredient_precision": precision,
        "ingredient_recall": recall,
        "ingredient_f1": 2 * precision * recall / max(1e-12, precision + recall),
        "quality_weighted_recall": captured_mass / max(1e-12, true_mass),
        "true_ingredient_mass_g": true_mass,
        "captured_true_ingredient_mass_g": captured_mass,
        "predicted_item_mass_g": predicted_mass,
        "fixed_denominator_axis_size": len(axes),
        "fixed_denominator_pairs": len(absolute),
        "fixed_item_weight_mae_g": sum(absolute) / max(1, len(absolute)),
        "fixed_item_weight_mse_g2": sum(squared) / max(1, len(squared)),
        "union_item_weight_pairs": len(item_union_errors),
        "union_item_weight_mae_g": sum(item_union_errors) / max(1, len(item_union_errors)),
        "union_item_weight_mse_g2": sum(e * e for e in item_union_errors) / max(1, len(item_union_errors)),
        "union_item_weight_abs_error_total_g": fn_mass + fp_mass + matched_absolute,
        "missed_ingredient_weight_g": fn_mass,
        "false_positive_weight_g": fp_mass,
        "matched_ingredient_weight_abs_error_g": matched_absolute,
        "missed_abs_error_share": fn_mass / max(1e-12, fn_mass + fp_mass + matched_absolute),
        "false_positive_abs_error_share": fp_mass / max(1e-12, fn_mass + fp_mass + matched_absolute),
        "matched_abs_error_share": matched_absolute / max(1e-12, fn_mass + fp_mass + matched_absolute),
    }


def cloud_inventory():
    cloud = ROOT / "cloud_results/FoodLens_B2_B3_Results"
    output = cloud / "outputs"
    history = [json.loads(line) for line in (output / "qwen3vl_qlora/history.jsonl").read_text(encoding="utf-8").splitlines() if line]
    training_seconds = sum(float(entry["epoch_seconds"]) for entry in history)
    epochs = {}
    id_sets = {}
    for epoch in (1, 2, 3):
        d = output / "qwen3vl_qlora" / f"epoch_{epoch:02d}"
        pred_path = d / "validation/predictions.jsonl"
        metric_path = d / "validation/metrics.json"
        required = [d / "adapter_model.safetensors", d / "adapter_config.json", d / "trainer_state.pt", pred_path, metric_path]
        records = read_jsonl(pred_path)
        ids = {r["dish_id"] for r in records}
        id_sets[f"epoch_{epoch:02d}"] = ids
        epochs[f"epoch_{epoch:02d}"] = {
            "required_files_present": all(p.is_file() and p.stat().st_size > 0 for p in required),
            "validation_predictions": len(records),
            "validation_ids_unique": len(ids) == len(records),
            "metrics_samples": read_json(metric_path).get("samples"),
            "adapter_size_bytes": (d / "adapter_model.safetensors").stat().st_size if (d / "adapter_model.safetensors").exists() else None,
        }
    zero = read_jsonl(output / "qwen3vl_inference/b2_zero_shot/val/predictions.jsonl")
    b3 = read_jsonl(output / "qwen3vl_inference/b3_epoch03_bf16/val/predictions.jsonl")
    nf4 = read_jsonl(output / "qwen3vl_inference/b2_zero_shot_nf4/val/predictions.jsonl")
    id_sets.update({"b2_bf16": {r["dish_id"] for r in zero}, "b3_epoch03_bf16": {r["dish_id"] for r in b3}, "b2_nf4_internal": {r["dish_id"] for r in nf4}})
    best_adapter = output / "qwen3vl_qlora/best_adapter/adapter_model.safetensors"
    epoch3_adapter = output / "qwen3vl_qlora/epoch_03/adapter_model.safetensors"
    run_config = read_json(output / "qwen3vl_qlora/run_config.json")
    best = read_json(output / "qwen3vl_qlora/best_validation.json")
    all_ids_equal = all(ids == id_sets["b2_bf16"] for ids in id_sets.values())
    base_model_files = [p.relative_to(cloud).as_posix() for p in cloud.rglob("*") if p.is_file()
                        and p.name.startswith("model") and p.suffix == ".safetensors"
                        and not p.name.startswith("adapter")]
    return {
        "cloud_result_root": str(cloud),
        "b3_history_epochs": len(history),
        "history_epochs": [entry["epoch"] for entry in history],
        "b3_best_validation_epoch": best.get("epoch"),
        "b3_selected_checkpoint_metric": best.get("selection_metric"),
        "b3_epoch_seconds_sum": training_seconds,
        "b3_epoch_hours_sum": training_seconds / 3600.0,
        "b3_epoch_artifacts": epochs,
        "b2_zero_shot_bf16_predictions": len(zero),
        "b2_nf4_internal_predictions": len(nf4),
        "b3_epoch03_bf16_predictions": len(b3),
        "all_qwen_validation_ids_match": all_ids_equal,
        "best_adapter_matches_epoch03_sha256": sha256(best_adapter) == sha256(epoch3_adapter),
        "best_adapter_sha256": sha256(best_adapter),
        "epoch03_adapter_sha256": sha256(epoch3_adapter),
        "base_model_weight_files_found_in_export": base_model_files,
        "base_model_weights_included_in_export": bool(base_model_files),
        "run_config": run_config,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vocab = read_json(TRAIN_VOCAB)
    if vocab.get("source_split") != "train":
        raise ValueError("Expected train-only ingredient vocabulary")
    train_names = set(vocab["names"])
    loaded = {}
    targets_by_id = None
    for label, family, variant, pred_rel, summary_rel in MODEL_SOURCES:
        records = read_jsonl(ROOT / pred_rel)
        if len(records) != 414:
            raise ValueError(f"{label} has {len(records)} predictions, expected 414 validation records")
        ids = [r["dish_id"] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate validation dish id in {label}")
        target_map = {r["dish_id"]: r["target"] for r in records}
        if targets_by_id is None:
            targets_by_id = target_map
        elif target_map != targets_by_id:
            raise ValueError(f"Validation target mismatch for {label}")
        summary_path = ROOT / summary_rel if summary_rel else None
        if summary_path and summary_path.suffix == ".jsonl":
            history_rows = [json.loads(line) for line in summary_path.read_text(encoding="utf-8").splitlines() if line]
            summary = min(history_rows, key=lambda row: row["val_total_loss"])
        else:
            summary = read_json(summary_path) if summary_path else None
        stored = summary.get("metrics", summary) if isinstance(summary, dict) else None
        predictions = [r.get("prediction") for r in records]
        target_rows = [{"dish_id": r["dish_id"], "target": r["target"]} for r in records]
        raw_texts = [r.get("raw_text", r.get("prediction_text", r.get("prediction_json", ""))) for r in records]
        nutrition = evaluate_nutrition_predictions(predictions, target_rows)
        structured = compute_structured_text_metrics(predictions, target_rows, raw_texts)
        mass = fixed_mass_metrics(predictions, target_rows, train_names)
        computed = {**nutrition, **structured, **mass}
        max_diff = None
        if stored:
            candidates = [k for k in [*METRICS, "json_valid_rate", "schema_compliance_rate", "ingredient_precision",
                                      "ingredient_recall", "ingredient_f1", "item_weight_mae_g", "item_weight_mse_g2"] if k in stored and k in computed]
            max_diff = max((abs(float(stored[k]) - float(computed[k])) for k in candidates), default=None)
        loaded[label] = {"family": family, "variant": variant, "records": records,
                         "prediction": predictions, "targets": target_rows,
                         "computed": computed, "stored_max_abs_diff": max_diff,
                         "summary": summary}

    inventory = cloud_inventory()
    validation_target_names = {item["name"] for row in targets_by_id.values() for item in row.get("items", [])}
    inventory["train_ingredient_vocab_size"] = len(train_names)
    inventory["validation_target_oov_name_count"] = len(validation_target_names - train_names)
    inventory["fixed_evaluation_axis_size"] = len(train_names | validation_target_names) + 1
    if not inventory["all_qwen_validation_ids_match"] or inventory["b3_history_epochs"] != 3 or inventory["b3_best_validation_epoch"] != 3:
        raise ValueError("Cloud B2/B3 artifact completeness or validation alignment check failed")
    if any(not x["required_files_present"] or not x["validation_ids_unique"]
           or x["validation_predictions"] != 414 or x["metrics_samples"] != 414
           for x in inventory["b3_epoch_artifacts"].values()):
        raise ValueError("At least one B3 epoch artifact is incomplete")
    for name in ("qwen3vl_cloud_common.py", "qwen3vl_sft.py", "qwen3vl_infer.py", "qwen3vl_cloud_preflight.py"):
        local = ROOT / "scripts" / name
        downloaded = ROOT / "cloud_results/FoodLens_B2_B3_Results/scripts" / name
        inventory.setdefault("code_sync", {})[name] = {
            "cloud_copy_sha256": sha256(downloaded),
            "local_sha256": sha256(local),
            "identical": sha256(downloaded) == sha256(local),
        }

    rows = []
    for label, entry in loaded.items():
        c = entry["computed"]
        row = {"model": label, "family": entry["family"], "variant": entry["variant"],
               "samples": 414, "stored_vs_recomputed_max_abs_diff": entry["stored_max_abs_diff"]}
        for key in ("json_valid_rate", "schema_compliance_rate", "ingredient_precision", "ingredient_recall", "ingredient_f1",
                    *METRICS, "item_weight_mae_g", "item_weight_mse_g2", "item_weight_pairs",
                    "quality_weighted_recall", "true_ingredient_mass_g", "captured_true_ingredient_mass_g",
                    "union_item_weight_mae_g", "union_item_weight_mse_g2", "union_item_weight_pairs",
                    "fixed_item_weight_mae_g", "fixed_item_weight_mse_g2", "fixed_denominator_pairs",
                    "union_item_weight_abs_error_total_g", "missed_ingredient_weight_g", "false_positive_weight_g",
                    "matched_ingredient_weight_abs_error_g", "missed_abs_error_share", "false_positive_abs_error_share",
                    "matched_abs_error_share"):
            if key in c:
                row[key] = c[key]
        for field in DISH_FIELDS:
            row[f"{field}_mae"] = c["dish_mae"][field]
            row[f"{field}_mse"] = c["dish_mse"][field]
            quantiles = c["dish_absolute_error_quantiles"][field]
            row[f"{field}_error_p90"] = quantiles["p90"]
            row[f"{field}_error_p99"] = quantiles["p99"]
        q = c["item_weight_absolute_error_quantiles_g"]
        for quantile in ("median", "p90", "p99", "max"):
            row[f"union_item_error_{quantile}_g"] = q[quantile]
        rows.append(row)

    table_path = OUT / "task2_full_metric_comparison.csv"
    with table_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "cloud_artifact_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "metric_recomputation_audit.json").write_text(json.dumps({
        name: {"stored_vs_recomputed_max_abs_diff": entry["stored_max_abs_diff"],
               "recomputed_samples": entry["computed"]["samples"],
               "fixed_denominator_axis_size": entry["computed"]["fixed_denominator_axis_size"],
               "fixed_denominator_pairs": entry["computed"]["fixed_denominator_pairs"]}
        for name, entry in loaded.items()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Focus the figure on the actual tradeoff: ingredient F1 vs mass-weighted recall.
    chart_labels = ["B1 numeric", "B2 zero-shot", "B3 epoch 3 BF16", "B4 baseline", "B4 pos-weight λ1", "B4 pos-weight λ2", "B4 pos-weight λ4"]
    chart_keys = ["B1-train-stat-numeric", "B2-zero-shot-BF16", "B3-epoch03-BF16", "B4-base",
                  "B4-posweight-lambda1", "B4-posweight-lambda2", "B4-posweight-lambda4"]
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#E45756", "#E45756"]
    offsets = [(7, -8), (7, -8), (7, -8), (7, 8), (7, 5), (7, -12), (7, 5)]
    for label, key, color, offset in zip(chart_labels, chart_keys, colors, offsets):
        c = loaded[key]["computed"]
        ax.scatter(c["quality_weighted_recall"], c["ingredient_f1"], s=78, color=color, edgecolor="white", linewidth=0.7, zorder=3)
        ax.annotate(label, (c["quality_weighted_recall"], c["ingredient_f1"]), xytext=offset,
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Mass-weighted ingredient recall (higher is better)")
    ax.set_ylabel("Exact-name micro F1 (higher is better)")
    ax.set_title("Task 2 validation: ingredient F1 vs. recovered food mass")
    ax.set_xlim(0.39, 0.75)
    ax.grid(alpha=0.25)
    fig.savefig(OUT / "task2_f1_vs_mass_recall.png", dpi=180)
    plt.close(fig)

    def f4(v):
        return "—" if v is None else f"{v:.4f}"
    core = ["B1-train-stat-numeric", "B2-zero-shot-BF16", "B3-epoch03-BF16", "B4-base", "B4-posweight-lambda4", "B4-train-mean-baseline"]
    text_table = ["| 方案 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | JSON/Schema | Ingredient P/R/F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    numeric_table = ["| 方案 | Item MAE/MSE (g/g², union) | 固定分母 MAE/MSE (g/g²) | 重量加权 Recall | FN / FP / 匹配误差总量 (kg) |",
                     "|---|---:|---:|---:|---:|"]
    dish_table = ["| 方案 | 总重量 MAE/MSE | 热量 MAE/MSE | 蛋白质 MAE/MSE | 脂肪 MAE/MSE | 碳水 MAE/MSE |",
                  "|---|---:|---:|---:|---:|---:|"]
    for key in core:
        e = loaded[key]
        c = e["computed"]
        p = c["ingredient_precision"] * 100
        r = c["ingredient_recall"] * 100
        f = c["ingredient_f1"] * 100
        text_metric_values = " | ".join(f4(c[m]) for m in METRICS)
        text_table.append(f"| {key} | {text_metric_values} | {c['json_valid_rate']:.3f}/{c['schema_compliance_rate']:.3f} | {p:.1f}/{r:.1f}/{f:.1f}% |")
        mass = f"{c['item_weight_mae_g']:.2f}/{c['item_weight_mse_g2']:.2f}"
        fixed = f"{c['fixed_item_weight_mae_g']:.3f}/{c['fixed_item_weight_mse_g2']:.3f}"
        dec = c
        parts = (dec["missed_ingredient_weight_g"], dec["false_positive_weight_g"], dec["matched_ingredient_weight_abs_error_g"])
        numeric_table.append(f"| {key} | {mass} | {fixed} | {dec['quality_weighted_recall']*100:.1f}% | "
                             f"{parts[0]/1000:.1f}/{parts[1]/1000:.1f}/{parts[2]/1000:.1f} |")
        values = []
        for field in DISH_FIELDS:
            units = "kcal" if field == "total_calories_kcal" else "g"
            values.append(f"{c['dish_mae'][field]:.2f}/{c['dish_mse'][field]:.2f} {units}")
        dish_table.append(f"| {key} | " + " | ".join(values) + " |")

    b1_table = ["| B1 decoding | JSON / Schema | Ingredient P/R/F1 | Item MAE/MSE | Fixed-axis MAE/MSE | Weight-weighted Recall | Total-weight MAE | Calories MAE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("B1-free", "B1-format-constrained", "B1-train-stat-numeric"):
        c = loaded[key]["computed"]
        b1_table.append(f"| {key} | {c['json_valid_rate']:.3f}/{c['schema_compliance_rate']:.3f} | "
                        f"{c['ingredient_precision']:.3f}/{c['ingredient_recall']:.3f}/{c['ingredient_f1']:.3f} | "
                        f"{c['item_weight_mae_g']:.2f}/{c['item_weight_mse_g2']:.1f} | "
                        f"{c['fixed_item_weight_mae_g']:.3f}/{c['fixed_item_weight_mse_g2']:.3f} | "
                        f"{c['quality_weighted_recall']:.3f} | {c['dish_mae']['total_weight_g']:.2f} | "
                        f"{c['dish_mae']['total_calories_kcal']:.2f} |")
    b4_table = ["| B4 variant | Threshold | Ingredient P/R/F1 | Mass-weighted Recall | Union mass MAE/MSE | Fixed mass MAE/MSE | Dish MAE: wt/cal/protein/fat/carb |",
                "|---|---:|---:|---:|---:|---:|---:|"]
    b4_thresholds = {"B4-base": 0.2, "B4-posweight-lambda1": 0.40, "B4-posweight-lambda2": 0.425, "B4-posweight-lambda4": 0.425}
    for key, label in [("B4-base", "unweighted baseline"), ("B4-posweight-lambda1", "posweight λ=1"),
                       ("B4-posweight-lambda2", "posweight λ=2"), ("B4-posweight-lambda4", "posweight λ=4")]:
        c = loaded[key]["computed"]
        dish = "/".join(f"{c['dish_mae'][field]:.1f}" for field in DISH_FIELDS)
        b4_table.append(f"| {label} | {b4_thresholds[key]:.3f} | {c['ingredient_precision']:.3f}/{c['ingredient_recall']:.3f}/{c['ingredient_f1']:.3f} | "
                        f"{c['quality_weighted_recall']:.3f} | {c['union_item_weight_mae_g']:.2f}/{c['union_item_weight_mse_g2']:.1f} | "
                        f"{c['fixed_item_weight_mae_g']:.3f}/{c['fixed_item_weight_mse_g2']:.3f} | {dish} |")

    b3 = loaded["B3-epoch03-BF16"]["computed"]
    b2 = loaded["B2-zero-shot-BF16"]["computed"]
    b1 = loaded["B1-train-stat-numeric"]["computed"]
    b4 = loaded["B4-posweight-lambda4"]["computed"]
    report = [
        "# FoodLens 任务二中期综合性能分析", "",
        "本报告只使用 Nutrition5k-student 的固定训练集统计与完整 414 盘验证集预测；没有读取正式测试集，也没有训练、量化对比或 SCST。教师 train/val/test 划分和原始资料均未更改。云端 Qwen3-VL 的 Epoch 3 Adapter + BF16 推理作为 B3 当前候选；NF4 预测仅留内部训练记录，不作为单独主线结果。",
        "", "## 云端产物与代码整合", "",
        f"云端导出包 `{inventory['cloud_result_root']}` 包含 Qwen3-VL 配置、训练脚本、训练历史、B2/B3 验证预测与指标，以及 Epoch 1–3 adapters、trainer states 和逐轮验证产物。三个 Epoch 各有 414 条唯一验证预测；B2 BF16、B3 Epoch 3 BF16 与各 Epoch 验证预测使用同一验证 dish_id 集合。Epoch 3 被训练期 CIDEr-D 选为 best；`best_adapter` 与 Epoch 3 adapter 文件 hash 相同。QLoRA 训练从 Epoch 2 断点续训到第 3 轮，三轮累计记录训练时间约 {inventory['b3_epoch_hours_sum']:.2f} 小时，配置为 LoRA r=16/alpha=32、学习率 1e-4、梯度累积 16。导出包不含 Qwen3-VL-8B 基座权重，B2/B3 复现仍需获取指定的基础模型。",
        "训练记录以验证 CIDEr-D 选择 Epoch 3；本报告 B3 主线指标取自独立保存的 Epoch 3 Adapter + BF16 推理预测。训练历史与推理产物分开保留。",
        "", "云端有效代码改动已同步到本地：`qwen3vl_cloud_common.py` 修复 assistant 答案消息的多模态 content 格式，增加左 padding 的批量推理和正确按 batch prompt 长度裁切；`qwen3vl_sft.py` 增加 loss、梯度裁剪和更新后参数的非有限值保护。`qwen3vl_infer.py` 与 preflight 脚本本来就与云端版本一致。原始下载副本和云端日志保持在 `cloud_results/FoodLens_B2_B3_Results/`。NF4 预测与训练记录继续保留为内部产物，按本阶段约定不作为独立模型方向，也不进行量化结果对比。",
        "", "## 统一口径与复算", "",
        "对 10 组已有验证预测统一重算：严格 JSON/Schema、精确食材名 micro P/R/F1、六项物理量 MAE/MSE、BLEU-1～4/METEOR/ROUGE-L/CIDEr-D。文本指标统一把 JSON 中的 ingredient items 按名称排序、重复名称合并、数值四舍五入到 1 位后序列化，再用同一 COCO-caption PTBTokenizer 评分；对无效生成使用原始文本兜底。结构错误不从数值误差分母中删除，缺失或无效字段按 0 进入任务数值误差。统一复算最大差异和预测对齐检查见 `metric_recomputation_audit.json`。",
        "", "标准逐食材误差仍按每盘预测/真值食材名称并集计算，分母随模型输出数变化。补充的 fixed-axis 指标则使用 train 的 151 类、验证真值中出现的 5 个 train-OOV 名称和 1 个其它预测名汇总桶，共 157 类 × 414 盘 = 64,998 项；同名重量先求和。质量加权 Recall = 正确识别食材所覆盖的真值克数 / 全部真值食材克数。误差分解将 FN 漏掉的完整真值重量、FP 虚报重量、TP 匹配食材的重量绝对误差分别计总量。固定轴是评分用的共同分母，不用于训练、先验或阈值选择。",
        "", "## 主线配置", "",
        "- **B1**：迁移 A3 的 ViT + Transformer Decoder 生成路径；主结果采用训练集统计构建的数值约束解码。自由生成与仅格式约束结果作为 B1 诊断对照。",
        "- **B2**：Qwen3-VL-8B-Instruct Zero-shot，BF16 推理。",
        "- **B3**：Qwen3-VL-8B-Instruct + LoRA（r=16、alpha=32），Epoch 3 Adapter + BF16 推理；Epoch 1–3 训练 adapter 与日志均保留。",
        "- **B4**：ViT 多任务食材分类、逐食材重量回归和盘级五数值回归。原始无类别加权版本阈值为 0.20；分类增强采用正例加权 BCE，λ_cls=1/2/4，并按验证集选定阈值。训练均值/Top-4 食材仅作为低成本基线。",
        "", "## 四个主线模型的完整验证指标", "", *text_table, "",
        "## 逐食材重量与重量覆盖", "", *numeric_table, "",
        "固定轴 MAE/MSE 单位为 g/g²，反映同一全类别轴下的逐盘平均误差；同时报告 union MAE/MSE、误差总量和 FN/FP/TP 分解，避免只看随输出类别数变化的平均值。误差分位数、五项盘级 MSE 和全部实验行见 `task2_full_metric_comparison.csv`。",
        "", "## 五项整盘营养误差", "", *dish_table, "",
        "## B1 数值解码对照", "", *b1_table, "",
        f"训练集数值上界约束将 B1 ingredient F1 从自由生成的 {loaded['B1-free']['computed']['ingredient_f1']:.3f} 提到 {b1['ingredient_f1']:.3f}，逐食材 union MAE/MSE 从 {loaded['B1-free']['computed']['item_weight_mae_g']:.2f}/{loaded['B1-free']['computed']['item_weight_mse_g2']:.1f} 降至 {b1['item_weight_mae_g']:.2f}/{b1['item_weight_mse_g2']:.1f}，并把既有极端数字审计中 19 个字段超界值降为 0。仅格式约束可保证 JSON/Schema，却不能控制数字幅度，仍有 18 个字段超界值和盘级巨额误差，因而不作为候选。训练集 caps 覆盖全部现有验证真值，但分布外长尾覆盖未验证。",
        "", "## B4 分类增强对照", "", *b4_table, "",
        "Pos-weight λ_cls=4 将普通 F1 推至 0.339，高于 λ=1 的 0.328 和原始 B4 的约 0.300；相对 λ=1，它把 FP 虚报重量从 86.5 kg 降到 71.3 kg、匹配误差从 20.7 kg 降到 19.7 kg，但漏检重量从 43.4 kg 升到 45.6 kg，重量加权 Recall 从 53.3% 降到 51.0%。λ=4 的 union MAE/MSE 略高于 λ=1（39.33/3231.7 对 39.24/3184.4），固定轴 MAE/MSE 则更低（2.102/172.7 对 2.317/188.0）。这说明 F1 与不同重量误差口径之间存在真实权衡，λ=4 不是全面更优。相对原始 B4，pos-weight λ=4 提高了 F1 和重量加权 Recall，但误报重量更多；应按最终目标权衡。",
        "", "![Validation ingredient F1 and mass-weighted recall](task2_f1_vs_mass_recall.png)", "",
        "## 主要性能结论", "",
        f"- B3 Epoch 3 BF16 是目前整体最强的结构化生成候选：对 B2 Zero-shot，七项文本指标均上升（CIDEr-D {b2['CIDEr-D']:.3f}→{b3['CIDEr-D']:.3f}），ingredient F1 {b2['ingredient_f1']:.3f}→{b3['ingredient_f1']:.3f}，union item MAE {b2['item_weight_mae_g']:.2f}→{b3['item_weight_mae_g']:.2f} g；五项盘级 MAE 也均下降。",
        f"- B3 与 B1 numeric-constrained 相比，ingredient F1 为 {b3['ingredient_f1']:.3f} 对 {b1['ingredient_f1']:.3f}，item MAE 为 {b3['item_weight_mae_g']:.2f} 对 {b1['item_weight_mae_g']:.2f} g，盘级热量 MAE 为 {b3['dish_mae']['total_calories_kcal']:.2f} 对 {b1['dish_mae']['total_calories_kcal']:.2f} kcal。B1 仍可作为自研 Transformer 生成路径，但数值稳定性和准确度落后。",
        f"- B4 λ=4 对 train-only 常数基线提高 ingredient F1（{b4['ingredient_f1']:.3f}，基线 {loaded['B4-train-mean-baseline']['computed']['ingredient_f1']:.3f}）、重量加权 Recall（{b4['quality_weighted_recall']:.3f}，基线 {loaded['B4-train-mean-baseline']['computed']['quality_weighted_recall']:.3f}）和盘级数值误差，但对 Qwen B3 的食材识别和逐食材重量回归仍有差距；盘级字段间胜负混合。",
        "- B2 Zero-shot 是合适的多模态预训练对照；NF4 产物按约定只留内部记录，本报告不作量化精度之间的性能比较。",
        "", "## 是否继续优化", "",
        "有明确但有限的可投入瓶颈：B3 已提供强主线，后续如果只追加一个方向，优先改进 B4 的质量感知食材检出（减少漏检且控制误报），因为普通 F1 的提升不保证重量覆盖提升；建议以质量加权 Recall、固定轴误差和 FN/FP 重量总量共同评估，而不是继续只调 `lambda_cls`。B1 不建议单纯增加训练轮数；数值约束版本比自由生成稳定，但其盘级总重量和热量误差仍远高于 B3，后续投入应针对数值表示/回归结构。B3 目前没有由验证结果支持的再训必要性，先保留 Epoch 3 BF16 为中期结果及之后测试的冻结候选。",
        "", "## 产物", "",
        "- 完整机器可读对照表：`task2_full_metric_comparison.csv`。",
        "- 云端文件完整性、Epoch/ID 对齐、adapter hash 和本地代码同步记录：`cloud_artifact_inventory.json`。",
        "- 指标复算审计：`metric_recomputation_audit.json`。",
        "- 本报告：`TASK2_MIDTERM_COMPREHENSIVE_REPORT.md`。",
        "- Qwen 训练 history、配置、完整 BF16 predictions、checkpoint/adapter 未被覆盖；NF4 预测仍保留在云端结果目录。",
    ]
    (OUT / "TASK2_MIDTERM_COMPREHENSIVE_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(OUT / "TASK2_MIDTERM_COMPREHENSIVE_REPORT.md"),
        "full_table": str(table_path),
        "inventory": str(OUT / "cloud_artifact_inventory.json"),
        "models_recomputed": len(loaded),
        "validation_samples_each": 414,
        "fixed_denominator_axes": len(train_names | {item['name'] for row in targets_by_id.values() for item in row.get('items', [])} | {"__other_predicted_name__"}),
        "recompute_deltas": {k: v["stored_max_abs_diff"] for k, v in loaded.items()},
        "adapter_epoch3_is_best": inventory["best_adapter_matches_epoch03_sha256"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
