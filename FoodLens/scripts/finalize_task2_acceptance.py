"""Final validation-only task-2 evaluation and pre-test acceptance diagnostics."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/task2_final_acceptance"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/.matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, load_split
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from scripts.summarize_task2_midterm import fixed_mass_metrics, read_jsonl

TEXT_FIELDS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")
SOURCES = [
    ("B1-numeric-constrained", "B1", "outputs/b1_constrained_decoding/train_stat_numeric_constrained/val_predictions.jsonl"),
    ("B2-zero-shot-BF16", "B2", "cloud_results/FoodLens_B2_B3_Results/outputs/qwen3vl_inference/b2_zero_shot/val/predictions.jsonl"),
    ("B3-epoch03-BF16", "B3", "cloud_results/FoodLens_B2_B3_Results/outputs/qwen3vl_inference/b3_epoch03_bf16/val/predictions.jsonl"),
    ("B3-dish-calibrated-OOF", "B3", "outputs/task2_final_acceptance/b3_dish_calibration_oof_predictions.jsonl"),
    ("B4-unweighted", "B4", "outputs/b4_nutrition5k_student/predictions/20261201_231627/epoch_015/val_predictions.jsonl"),
    ("B4-posweight-lambda1", "B4", "outputs/b4_final_local/validation/cls1/val_predictions.jsonl"),
    ("B4-posweight-lambda2", "B4", "outputs/b4_final_local/validation/cls2/val_predictions.jsonl"),
    ("B4-posweight-lambda4", "B4", "outputs/b4_final_local/validation/cls4/val_predictions.jsonl"),
    ("B4-mass-aware", "B4", "outputs/b4_nutrition5k_mass_aware/predictions/20261203_175539/epoch_019/val_predictions.jsonl"),
    ("B4-train-only-baseline", "Baseline", "outputs/b4_nutrition5k_student/baselines/val_predictions.jsonl"),
]


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    point = (len(ordered) - 1) * fraction
    lo, hi = int(math.floor(point)), int(math.ceil(point))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - point) + ordered[hi] * (point - lo)


def item_map(prediction):
    result = {}
    items = prediction.get("items", []) if isinstance(prediction, dict) else []
    if not isinstance(items, list):
        return result
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            mass = number(item.get("weight_g"))
            if mass is not None:
                result[item["name"]] = result.get(item["name"], 0.0) + mass
    return result


def numerical_integrity(label, records, train_records):
    plate = {field: {"pred": [], "target": [], "errors": [], "signed": [], "invalid": 0,
                     "negative": 0, "above_train_p99": 0, "above_train_max": 0,
                     "extreme_samples": []} for field in NUTRITION_FIELDS}
    item_pred_values, item_train_values = [], []
    item_invalid = item_negative = item_above_p99 = item_above_max = 0
    malformed = 0
    target_sum_by_field = {field: 0.0 for field in NUTRITION_FIELDS}
    item_sum_abs_diff, item_sum_relative = [], []
    within_5 = within_10 = 0
    consistency_rows = []
    top_errors = {field: [] for field in NUTRITION_FIELDS}
    for row in train_records:
        for item in row["target"]["items"]:
            mass = number(item.get("weight_g"))
            if mass is not None and mass >= 0:
                item_train_values.append(mass)
    train_limits = {}
    for field in NUTRITION_FIELDS:
        values = [number(row["target"].get(field)) for row in train_records]
        values = [value for value in values if value is not None and value >= 0]
        train_limits[field] = {"p99": percentile(values, 0.99), "max": max(values) if values else None}
    item_limits = {"p99": percentile(item_train_values, 0.99), "max": max(item_train_values) if item_train_values else None}

    for row in records:
        prediction = row.get("prediction")
        if not isinstance(prediction, dict):
            malformed += 1
            prediction = {}
        predicted_items = item_map(prediction)
        item_sum = sum(predicted_items.values())
        dish_total = number(prediction.get("total_weight_g"))
        if dish_total is None:
            dish_total = 0.0
        diff = item_sum - dish_total
        relative = abs(diff) / max(abs(dish_total), 1.0)
        item_sum_abs_diff.append(abs(diff))
        item_sum_relative.append(relative)
        within_5 += int(relative <= 0.05)
        within_10 += int(relative <= 0.10)
        consistency_rows.append({"dish_id": row["dish_id"], "item_sum_g": item_sum,
                                 "predicted_total_weight_g": dish_total,
                                 "item_sum_minus_total_g": diff, "relative_abs_difference": relative})
        raw_items = prediction.get("items", []) if isinstance(prediction.get("items", []), list) else []
        for item in raw_items:
            if not isinstance(item, dict):
                item_invalid += 1
                continue
            mass = number(item.get("weight_g"))
            if mass is None:
                item_invalid += 1
                continue
            item_pred_values.append(mass)
            item_negative += int(mass < 0)
            item_above_p99 += int(item_limits["p99"] is not None and mass > item_limits["p99"])
            item_above_max += int(item_limits["max"] is not None and mass > item_limits["max"])
        for field in NUTRITION_FIELDS:
            pred = number(prediction.get(field))
            target = number(row["target"].get(field))
            if pred is None:
                plate[field]["invalid"] += 1
                pred = 0.0
            if target is None:
                continue
            error = pred - target
            absolute = abs(error)
            plate[field]["pred"].append(pred)
            plate[field]["target"].append(target)
            plate[field]["errors"].append(absolute)
            plate[field]["signed"].append(error)
            target_sum_by_field[field] += target
            plate[field]["negative"] += int(pred < 0)
            plate[field]["above_train_p99"] += int(train_limits[field]["p99"] is not None and pred > train_limits[field]["p99"])
            plate[field]["above_train_max"] += int(train_limits[field]["max"] is not None and pred > train_limits[field]["max"])
            top_errors[field].append((absolute * absolute, row["dish_id"], pred, target, error))

    consistency_rows.sort(key=lambda item: item["relative_abs_difference"], reverse=True)
    fields = {}
    for field in NUTRITION_FIELDS:
        values = plate[field]
        errors = values["errors"]
        signed = values["signed"]
        denominator = target_sum_by_field[field]
        count_top1 = max(1, math.ceil(len(errors) * 0.01))
        count_top5 = max(1, math.ceil(len(errors) * 0.05))
        squared = sum(error * error for error in errors)
        top = sorted(top_errors[field], reverse=True)
        fields[field] = {
            "pred_mean": sum(values["pred"]) / max(1, len(values["pred"])),
            "target_mean": sum(values["target"]) / max(1, len(values["target"])),
            "mean_signed_error": sum(signed) / max(1, len(signed)),
            "aggregate_relative_bias_percent": 100.0 * sum(signed) / max(1e-12, denominator),
            "PMAE_percent": 100.0 * sum(errors) / max(1e-12, denominator),
            "absolute_error_median": percentile(errors, 0.5),
            "absolute_error_p90": percentile(errors, 0.9),
            "absolute_error_p99": percentile(errors, 0.99),
            "absolute_error_max": max(errors) if errors else None,
            "train_p99": train_limits[field]["p99"],
            "train_max": train_limits[field]["max"],
            "predictions_above_train_p99": values["above_train_p99"],
            "predictions_above_train_max": values["above_train_max"],
            "negative_count": values["negative"],
            "invalid_count": values["invalid"],
            "top_1_percent_squared_error_share": sum(e[0] for e in top[:count_top1]) / max(1e-12, squared),
            "top_5_percent_squared_error_share": sum(e[0] for e in top[:count_top5]) / max(1e-12, squared),
            "largest_error_examples": [{"dish_id": e[1], "prediction": e[2], "target": e[3],
                                        "signed_error": e[4], "absolute_error": abs(e[4])}
                                       for e in top[:5]],
        }
    return {
        "non_object_prediction_count": malformed,
        "invalid_item_weight_count": item_invalid,
        "negative_item_weight_count": item_negative,
        "item_weights_above_train_p99_count": item_above_p99,
        "item_weights_above_train_max_count": item_above_max,
        "train_item_weight_p99_g": item_limits["p99"],
        "train_item_weight_max_g": item_limits["max"],
        "item_sum_minus_predicted_total_weight_g": {
            "mean_signed": sum(r["item_sum_minus_total_g"] for r in consistency_rows) / max(1, len(consistency_rows)),
            "mean_absolute": sum(item_sum_abs_diff) / max(1, len(item_sum_abs_diff)),
            "median_absolute": percentile(item_sum_abs_diff, 0.5),
            "p90_absolute": percentile(item_sum_abs_diff, 0.9),
            "p99_absolute": percentile(item_sum_abs_diff, 0.99),
            "max_absolute": max(item_sum_abs_diff) if item_sum_abs_diff else None,
            "within_5_percent_of_predicted_total": within_5 / max(1, len(records)),
            "within_10_percent_of_predicted_total": within_10 / max(1, len(records)),
            "relative_abs_diff_median": percentile(item_sum_relative, 0.5),
            "relative_abs_diff_p90": percentile(item_sum_relative, 0.9),
            "worst_examples": consistency_rows[:10],
        },
        "dish_fields": fields,
        "train_range_is_diagnostic_only": True,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_records = load_split((ROOT.parent / "annotations").resolve(), "train")
    vocab_payload = json.loads((ROOT / "data/processed/nutrition5k_student/ingredient_vocab.json").read_text(encoding="utf-8"))
    train_names = set(vocab_payload["to_id"])
    targets_by_id = None
    results = {}
    audit = {}
    target_rows_by_label = {}
    for label, family, path in SOURCES:
        records = read_jsonl(ROOT / path)
        if len(records) != 414 or len({row["dish_id"] for row in records}) != 414:
            raise ValueError(f"{label}: expected 414 unique validation predictions, got {len(records)}")
        target_map = {row["dish_id"]: row["target"] for row in records}
        if targets_by_id is None:
            targets_by_id = target_map
        elif target_map != targets_by_id:
            raise ValueError(f"{label}: validation targets do not match the common split")
        target_rows = [{"dish_id": row["dish_id"], "target": row["target"]} for row in records]
        predictions = [row.get("prediction") for row in records]
        raw = [row.get("raw_text", row.get("prediction_text", row.get("prediction_json", ""))) for row in records]
        numeric = evaluate_nutrition_predictions(predictions, target_rows)
        text = compute_structured_text_metrics(predictions, target_rows, raw)
        mass = fixed_mass_metrics(predictions, target_rows, train_names)
        result = {**numeric, **text, **mass}
        results[label] = {"family": family, "source": path, "metrics": result,
                          "records": records, "diagnostics": numerical_integrity(label, records, train_records)}
        target_rows_by_label[label] = target_rows
        audit[label] = {"samples": result["samples"], "prediction_ids_unique": True,
                        "metric_scoring": "canonical JSON + shared COCO-caption PTB tokenizer"}

    # Add train-only baseline to reproduce the prior final table.
    table_rows = []
    text_header = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D"]
    for label, entry in results.items():
        m = entry["metrics"]
        row = {"model": label, "family": entry["family"], "samples": m["samples"],
               "source_prediction_file": entry["source"], "json_valid_rate": m["json_valid_rate"],
               "schema_compliance_rate": m["schema_compliance_rate"],
               "ingredient_precision": m["ingredient_precision"], "ingredient_recall": m["ingredient_recall"],
               "ingredient_f1": m["ingredient_f1"], "quality_weighted_recall": m["quality_weighted_recall"],
               "union_item_weight_mae_g": m["union_item_weight_mae_g"],
               "union_item_weight_mse_g2": m["union_item_weight_mse_g2"],
               "union_item_weight_pairs": m["union_item_weight_pairs"],
               "fixed_item_weight_mae_g": m["fixed_item_weight_mae_g"],
               "fixed_item_weight_mse_g2": m["fixed_item_weight_mse_g2"],
               "fixed_denominator_pairs": m["fixed_denominator_pairs"],
               "missed_ingredient_weight_g": m["missed_ingredient_weight_g"],
               "false_positive_weight_g": m["false_positive_weight_g"],
               "matched_ingredient_weight_abs_error_g": m["matched_ingredient_weight_abs_error_g"],
               "union_abs_error_total_g": m["union_item_weight_abs_error_total_g"]}
        for field in text_header:
            row[field] = m[field]
        for field in NUTRITION_FIELDS:
            row[f"{field}_mae"] = m["dish_mae"][field]
            row[f"{field}_mse"] = m["dish_mse"][field]
            row[f"{field}_PMAE_percent"] = entry["diagnostics"]["dish_fields"][field]["PMAE_percent"]
            row[f"{field}_aggregate_bias_percent"] = entry["diagnostics"]["dish_fields"][field]["aggregate_relative_bias_percent"]
            row[f"{field}_abs_error_median"] = entry["diagnostics"]["dish_fields"][field]["absolute_error_median"]
            row[f"{field}_abs_error_p90"] = entry["diagnostics"]["dish_fields"][field]["absolute_error_p90"]
            row[f"{field}_abs_error_p99"] = entry["diagnostics"]["dish_fields"][field]["absolute_error_p99"]
            row[f"{field}_top1pct_MSE_share"] = entry["diagnostics"]["dish_fields"][field]["top_1_percent_squared_error_share"]
        consistency = entry["diagnostics"]["item_sum_minus_predicted_total_weight_g"]
        row["predicted_item_sum_vs_total_mean_abs_g"] = consistency["mean_absolute"]
        row["predicted_item_sum_vs_total_p90_abs_g"] = consistency["p90_absolute"]
        row["predicted_item_sum_within_10pct_rate"] = consistency["within_10_percent_of_predicted_total"]
        row["negative_item_weight_count"] = entry["diagnostics"]["negative_item_weight_count"]
        row["dish_negative_value_count"] = sum(entry["diagnostics"]["dish_fields"][f]["negative_count"] for f in NUTRITION_FIELDS)
        row["dish_value_above_train_max_count"] = sum(entry["diagnostics"]["dish_fields"][f]["predictions_above_train_max"] for f in NUTRITION_FIELDS)
        table_rows.append(row)
    fieldnames = list(table_rows[0])
    with (OUT / "task2_final_complete_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table_rows)

    diagnostics_payload = {label: entry["diagnostics"] for label, entry in results.items()}
    (OUT / "numeric_integrity_diagnostics.json").write_text(json.dumps(diagnostics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "validation_protocol_audit.json").write_text(json.dumps({
        "split": "Nutrition5k-student validation only",
        "samples": 414,
        "same_dish_ids_and_targets_for_all_models": True,
        "text_metrics": "canonical JSON serialization, duplicate ingredient aggregation, numeric rounding to 1 decimal, shared COCO-caption PTB tokenizer",
        "ingredient_matching": "exact name; duplicate names aggregated by sum",
        "union_item_weight_denominator": "per-dish union of predicted and target exact ingredient names",
        "fixed_item_weight_denominator": "train vocabulary + validation target OOV names + other-predicted bucket, shared across models",
        "quality_weighted_recall": "true mass of exact-name matched ingredients / total true ingredient mass",
        "PMAE": "sum over validation dishes of absolute prediction error / sum of target values * 100; not mean per-dish APE/MAPE",
        "test_split_read": False,
        "all_models_share_targets": audit,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Plot only models central to the final route.
    chart_labels = ["B1 numeric", "B2 zero-shot", "B3 epoch 3 BF16", "B4 λ=1", "B4 mass-aware", "B4 λ=4"]
    chart_keys = ["B1-numeric-constrained", "B2-zero-shot-BF16", "B3-epoch03-BF16", "B4-posweight-lambda1", "B4-mass-aware", "B4-posweight-lambda4"]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#E45756"]
    offsets = [(6, -9), (6, -9), (6, -9), (6, 6), (6, -11), (6, 6)]
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for label, key, color, offset in zip(chart_labels, chart_keys, colors, offsets):
        m = results[key]["metrics"]
        ax.scatter(m["quality_weighted_recall"], m["ingredient_f1"], s=85,
                   color=color, edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(label, (m["quality_weighted_recall"], m["ingredient_f1"]), xytext=offset,
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Mass-weighted ingredient recall")
    ax.set_ylabel("Exact-name ingredient micro F1")
    ax.set_title("Task 2 validation: ingredient recognition vs recovered food mass")
    ax.grid(alpha=0.25)
    fig.savefig(OUT / "task2_final_f1_vs_mass_recall.png", dpi=180)
    plt.close(fig)

    core = ["B1-numeric-constrained", "B2-zero-shot-BF16", "B3-epoch03-BF16", "B3-dish-calibrated-OOF",
            "B4-unweighted", "B4-posweight-lambda1", "B4-posweight-lambda2",
            "B4-posweight-lambda4", "B4-mass-aware"]
    text_lines = ["| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | JSON/Schema | P/R/F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    numeric_lines = ["| Model | Item MAE/MSE (union, g/g²) | Fixed MAE/MSE (g/g²) | Mass-weighted Recall | FN/FP/TP-error (kg) |",
                     "|---|---:|---:|---:|---:|"]
    dish_lines = ["| Model | Total weight MAE/MSE/PMAE | Calories MAE/MSE/PMAE | Protein MAE/MSE/PMAE | Fat MAE/MSE/PMAE | Carb MAE/MSE/PMAE |",
                  "|---|---:|---:|---:|---:|---:|"]
    for key in core:
        entry = results[key]
        m, d = entry["metrics"], entry["diagnostics"]
        values = " | ".join(f"{m[field]:.4f}" for field in TEXT_FIELDS)
        text_lines.append(f"| {key} | {values} | {m['json_valid_rate']:.3f}/{m['schema_compliance_rate']:.3f} | {m['ingredient_precision']:.3f}/{m['ingredient_recall']:.3f}/{m['ingredient_f1']:.3f} |")
        decomp = "/".join(f"{m[field]/1000:.1f}" for field in ("missed_ingredient_weight_g", "false_positive_weight_g", "matched_ingredient_weight_abs_error_g"))
        numeric_lines.append(f"| {key} | {m['union_item_weight_mae_g']:.2f}/{m['union_item_weight_mse_g2']:.1f} | {m['fixed_item_weight_mae_g']:.3f}/{m['fixed_item_weight_mse_g2']:.2f} | {m['quality_weighted_recall']:.3f} | {decomp} |")
        dish_values = []
        for field in NUTRITION_FIELDS:
            dish_values.append(f"{m['dish_mae'][field]:.2f}/{m['dish_mse'][field]:.1f}/{d['dish_fields'][field]['PMAE_percent']:.1f}%")
        dish_lines.append(f"| {key} | " + " | ".join(dish_values) + " |")

    b4_rows = []
    for key in ("B4-unweighted", "B4-posweight-lambda1", "B4-posweight-lambda2", "B4-posweight-lambda4", "B4-mass-aware"):
        m = results[key]["metrics"]
        d = results[key]["diagnostics"]
        fields = d["dish_fields"]
        b4_rows.append(f"| {key} | {m['ingredient_precision']:.3f}/{m['ingredient_recall']:.3f}/{m['ingredient_f1']:.3f} | {m['quality_weighted_recall']:.3f} | {m['union_item_weight_mae_g']:.2f}/{m['union_item_weight_mse_g2']:.1f} | {m['fixed_item_weight_mae_g']:.3f}/{m['fixed_item_weight_mse_g2']:.2f} | {fields['total_weight_g']['PMAE_percent']:.1f}/{fields['total_calories_kcal']['PMAE_percent']:.1f}/{fields['protein_g']['PMAE_percent']:.1f}/{fields['fat_g']['PMAE_percent']:.1f}/{fields['carbohydrate_g']['PMAE_percent']:.1f}% |")

    mass_aware = results["B4-mass-aware"]["metrics"]
    l1 = results["B4-posweight-lambda1"]["metrics"]
    b3 = results["B3-epoch03-BF16"]
    b3_num = b3["diagnostics"]
    b3_cons = b3_num["item_sum_minus_predicted_total_weight_g"]
    mass_num = results["B4-mass-aware"]["diagnostics"]
    mass_cons = mass_num["item_sum_minus_predicted_total_weight_g"]
    report = [
        "# FoodLens 任务二最终性能增强与测试前验收", "",
        "本报告复核 Nutrition5k-student 的同一 414 盘验证集，没有读取正式测试集、启动云端训练、量化对比或 SCST。四个核心模型及历史结果保留；新增的 B4 质量感知方案为唯一追加训练。测试集暂未运行。", "",
        "## 最终候选配置", "",
        "- **B1**：ViT + Transformer Decoder；保留 A3 迁移基础权重，候选推理采用 train-stat 数值约束。", 
        "- **B2**：Qwen3-VL-8B-Instruct Zero-shot，BF16。", 
        "- **B3**：Qwen3-VL-8B-Instruct + 三轮 QLoRA，Epoch 3 Adapter + BF16 基础模型推理；不追加训练。原始 B3 保留；数值候选另加验证集拟合的盘级字段标量校准，逐食材重量不变。", 
        "- **B4**：ViT 多任务网络；比较未加权、类别加权 λ_cls=1/2/4，以及本次质量感知 λ_cls=1。质量感知 checkpoint 按验证总损失选为 Epoch 19。正式测试主候选建议 λ_cls=1，因其重量加权 Recall 与 Union 重量误差优于其他加权配置；λ_cls=4 保留为 F1 倾向对照。", 
        "", "## 统一验证指标", "", *text_lines, "", "## 重量与盘级营养指标", "", *numeric_lines, "", *dish_lines, "",
        "固定分母逐食材误差使用 157 个共同类别轴 × 414 盘（64,998 项）；Union 口径仍按每盘预测/真实食材名并集计算。FN/FP/TP-error 分别为漏检真值总重量、误报预测重量及匹配食材的绝对重量误差总量（kg）。PMAE 是总绝对误差除以总真实值，不是逐样本 MAPE。B3 calibrated-OOF 是五折验证交叉拟合输出，每盘的尺度由其余四折估计；它提供未见折校准效果估计，和完整验证集原始 B3 行区别标注。", "",
        "## B4 质量感知方案对照", "",
        "| Variant | Ingredient P/R/F1 | Mass-weighted Recall | Union MAE/MSE | Fixed MAE/MSE | 五项盘级 PMAE：wt/cal/protein/fat/carb |",
        "|---|---:|---:|---:|---:|---:|", *b4_rows, "",
        f"本次质量权重只重加权正样本 BCE：`clamp((item_weight_g/42)^0.5, 0.5, 2.0)/1.029`，在训练集 8,368 个正例项上的均值为 1。训练集尺度、截断及类别权重均没有使用验证或测试目标；其他模型结构、分辨率、优化器、损失权重和训练划分沿用 λ_cls=1 raw 配置。小批检查在 RTX 4060 上用 2 张训练图完成前向/反向，全部损失和梯度有限且非零；完整训练运行 20 轮，验证按 val_total_loss 选择 Epoch 19，峰值显存约 0.62 GB。",
        f"与原正例类别加权 λ=1 相比，质量感知模型 F1 为 {mass_aware['ingredient_f1']:.3f} 对 {l1['ingredient_f1']:.3f}，重量加权 Recall 为 {mass_aware['quality_weighted_recall']:.3f} 对 {l1['quality_weighted_recall']:.3f}；逐食材 union MAE/MSE 为 {mass_aware['union_item_weight_mae_g']:.2f}/{mass_aware['union_item_weight_mse_g2']:.1f} 对 {l1['union_item_weight_mae_g']:.2f}/{l1['union_item_weight_mse_g2']:.1f}，固定分母 MAE/MSE 为 {mass_aware['fixed_item_weight_mae_g']:.3f}/{mass_aware['fixed_item_weight_mse_g2']:.1f} 对 {l1['fixed_item_weight_mae_g']:.3f}/{l1['fixed_item_weight_mse_g2']:.1f}。质量感知明显减少误报总重量，但降低重量加权 Recall，并未改善 Union 误差；盘级误差近似持平，故不替换现有 λ=1 主候选。",
        "", "## 数值一致性与异常诊断", "",
        f"B3 原始逐食材重量和减预测总重量的平均绝对差为 {b3_cons['mean_absolute']:.1f} g，中位数 {b3_cons['median_absolute']:.1f} g，P90 {b3_cons['p90_absolute']:.1f} g；质量感知 B4 对应为 {mass_cons['mean_absolute']:.1f}/{mass_cons['median_absolute']:.1f}/{mass_cons['p90_absolute']:.1f} g。原始 B3 的 97.1% 样本在预测总重量的 10% 内。B3 校准只调盘级数值、保持 item weights，校准后差值上升；这符合教师说明的可见食材重量和整盘总重量不必相等，正式测试报告仍会单独保留该诊断。",
        "B3 原始预测无负数、非法 JSON/Schema 或超过训练集最大值的盘级数值；总重量、热量、蛋白、脂肪、碳水均有系统性低估，其中总重量聚合偏差 −17.7%、热量 −28.1%。最大误差样本不会单独解释 MSE：总重量和热量最大 5 个样本分别约占平方误差 27.8% 和 21.6%，且所有 B3 盘级预测均未越过训练最大值。五折交叉拟合的盘级标量校准在总重量、热量 PMAE 上 5/5 折下降，蛋白和脂肪分别 4/5 折下降，碳水 2/5 折有改善；OOF 聚合 PMAE 分别变化 −2.28、−6.45、−4.08、−4.91、+0.10 个百分点。校准后五项盘级 MAE/MSE均改善或持平，逐食材输出不变，文本 CIDEr-D 下降约 0.01。基于可解释的共同偏差和 OOF 结果，建议冻结该简单校准为 B3 的数值推理配置，不裁剪单样本，不调整 item weights。",
        "", "## 最终验收结论与测试准备", "",
        "所有模型使用同一批 414 个验证 dish_id/targets、统一 JSON canonicalization、COCO-caption 文本分词、严格 Schema、exact-name 食材匹配与相同数值单位。完整复算表包含七项文本指标、JSON/Schema、P/R/F1、两种逐食材 MAE/MSE、质量加权 Recall、误差分解、五项盘级 MAE/MSE/PMAE、误差分位数与偏差诊断。",
        "B3 无实现错误或异常数值；已确认存在系统性低估，五折校准验证具有跨折改善，因此建议冻结 Epoch 3 Adapter + BF16 和五个盘级字段校准系数。原始 B3 结果仍保留，质量感知 B4 不替换既有 λ=1。",
        "506 张正式测试图片的下一步统一方案：锁定 B1 数值约束解码器、B2 Zero-shot BF16、B3 Epoch 3 Adapter + BF16 并应用验证拟合的五字段校准、B4 λ_cls=1 checkpoint 与验证阈值 0.400；一次性生成并保存校准前后预测，计算七项文本指标、食材 P/R/F1、逐食材 MAE/MSE、盘级五字段 MAE/MSE/PMAE、JSON/Schema 合规率及推理时间。所有模型统一 506 张范围，结果仅用于正式报告，不再据其调参。此阶段尚未运行测试。",
        "", f"![B4 and core model ingredient tradeoff](task2_final_f1_vs_mass_recall.png)", "",
        "## 产物", "",
        "- 全量指标表：`task2_final_complete_metrics.csv`。",
        "- 数值异常、bias、内部重量一致性及 MSE 异常样本诊断：`numeric_integrity_diagnostics.json`。",
        "- 固定验证集、评价口径和 PMAE 定义审计：`validation_protocol_audit.json`。",
        "- B3 五折校准诊断与拟合参数：`b3_scale_calibration_diagnostic.json`、`b3_dish_numeric_calibration.json`；测试推理后处理工具：`scripts/apply_b3_dish_calibration.py`。",
        "- 本报告：`TASK2_FINAL_ACCEPTANCE_REPORT.md`。",
        "- 新实验的独立配置、history、checkpoint 和验证预测保存在 `configs/b4_nutrition5k_mass_aware.yaml`、`checkpoints/b4_nutrition5k_mass_aware/`、`outputs/b4_nutrition5k_mass_aware/`。",
    ]
    (OUT / "TASK2_FINAL_ACCEPTANCE_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUT / "model_metrics_and_diagnostics.json").write_text(json.dumps({
        "metrics": {key: {"source": value["source"], **value["metrics"]} for key, value in results.items()},
        "diagnostics": diagnostics_payload,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(table_rows), "samples_each": 414,
                      "report": str(OUT / "TASK2_FINAL_ACCEPTANCE_REPORT.md"),
                      "csv": str(OUT / "task2_final_complete_metrics.csv"),
                      "B4_mass_aware_F1": mass_aware["ingredient_f1"],
                      "B4_mass_aware_mass_recall": mass_aware["quality_weighted_recall"],
                      "test_read": False}, indent=2))


if __name__ == "__main__":
    main()
