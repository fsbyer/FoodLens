"""Merge the final B3 continuation and its fresh OOF calibration into task-2 validation closeout.

Validation-only. It does not load an image, a model, or any test-split file.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/task2_final_acceptance/b3_continuation_final"
OLD = ROOT / "cloud_results/FoodLens_B2_B3_Results"
NEW = ROOT / "cloud_results/FoodLens_B3_Continue2_Stable_Results"
VAL_MANIFEST = ROOT / "data/cloud_qwen3vl/val.jsonl"
TRAIN_VOCAB = ROOT / "data/cloud_qwen3vl/ingredient_vocab_train.json"
OLD_COMPLETE_TABLE = ROOT / "outputs/task2_final_acceptance/task2_final_complete_metrics.csv"
COMPARISON = OUT / "comparison.json"
CAL_DIAG = OUT / "e4_calibration/diagnostic.json"
CAL_CONFIG = OUT / "e4_calibration/b3_dish_numeric_calibration.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, load_split
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from scripts.finalize_task2_acceptance import numerical_integrity
from scripts.summarize_task2_midterm import fixed_mass_metrics, read_jsonl

TEXT_FIELDS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_artifacts():
    val_rows = read_jsonl(VAL_MANIFEST)
    if len(val_rows) != 414 or len({row["dish_id"] for row in val_rows}) != 414:
        raise ValueError("Expected the fixed 414-row validation manifest")
    target_by_id = {row["dish_id"]: json.loads(row["target_json"]) for row in val_rows}
    sources = {
        "E3": OLD / "outputs/qwen3vl_inference/b3_epoch03_bf16/val",
        "E4": NEW / "outputs/qwen3vl_inference/b3_continue2_stable_epoch01_bf16/val",
        "E5": NEW / "outputs/qwen3vl_inference/b3_continue2_stable_epoch02_bf16/val",
    }
    prediction_rows = {}
    prediction_audit = {}
    expected_adapters = {
        "E3": "outputs/qwen3vl_qlora/epoch_03",
        "E4": "outputs/qwen3vl_qlora_continue2_stable/epoch_01",
        "E5": "outputs/qwen3vl_qlora_continue2_stable/epoch_02",
    }
    for label, folder in sources.items():
        for filename in ("predictions.jsonl", "metrics.json", "run_metadata.json"):
            path = folder / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty {label} validation artifact: {path}")
        rows = read_jsonl(folder / "predictions.jsonl")
        ids = [row.get("dish_id") for row in rows]
        if len(rows) != 414 or len(set(ids)) != 414 or set(ids) != set(target_by_id):
            raise ValueError(f"{label} predictions do not exactly cover the fixed validation split")
        if any(row.get("target") != target_by_id[row["dish_id"]] for row in rows):
            raise ValueError(f"{label} prediction targets differ from the validation manifest")
        meta = read_json(folder / "run_metadata.json")
        if (meta.get("model_id") != "Qwen/Qwen3-VL-8B-Instruct" or meta.get("quantized") is not False
                or meta.get("split") != "val" or meta.get("samples") != 414
                or meta.get("adapter") != expected_adapters[label]
                or meta.get("decoding") != {"do_sample": False, "max_new_tokens": 256}):
            raise ValueError(f"{label} run metadata does not match the frozen inference protocol")
        legacy_missing = []
        if label == "E3":
            for key in ("inference_dtype", "preprocessing", "evaluation_batch_size"):
                if key not in meta:
                    legacy_missing.append(key)
        else:
            if (meta.get("inference_dtype") != "bfloat16"
                    or meta.get("preprocessing") != {"min_pixels": 200704, "max_pixels": 401408}
                    or meta.get("evaluation_batch_size") != 4):
                raise ValueError(f"{label} BF16 inference metadata mismatch")
        metrics = read_json(folder / "metrics.json")
        if (metrics.get("samples") != 414 or metrics.get("json_valid_rate") != 1.0
                or metrics.get("schema_compliance_rate") != 1.0):
            raise ValueError(f"{label} saved metrics incomplete or JSON/Schema rate is not 100%")
        prediction_rows[label] = rows
        prediction_audit[label] = {
            "prediction_file": str((folder / "predictions.jsonl").relative_to(ROOT)),
            "samples": len(rows), "unique_ids": len(set(ids)), "targets_match_manifest": True,
            "run_metadata": meta, "saved_metrics_samples": metrics["samples"],
            "json_valid_rate": metrics["json_valid_rate"],
            "schema_compliance_rate": metrics["schema_compliance_rate"],
            "legacy_metadata_fields_missing": legacy_missing,
        }

    run_root = NEW / "outputs/qwen3vl_qlora_continue2_stable"
    run_config = read_json(run_root / "run_config.json")
    if (run_config.get("initial_adapter", "").replace("\\", "/").endswith("outputs/qwen3vl_qlora/epoch_03") is False
            or run_config.get("learning_rate") != 1e-5 or run_config.get("epochs") != 2
            or run_config.get("max_nonfinite_events_per_epoch") != 3):
        raise ValueError("The continuation run_config does not match the stable low-LR setup")
    history = [json.loads(line) for line in (run_root / "history.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(history) != 2:
        raise ValueError("Expected exactly two continuation training history rows")
    checkpoint_audit = {}
    for epoch in (1, 2):
        folder = run_root / f"epoch_{epoch:02d}"
        adapter_config = read_json(folder / "adapter_config.json")
        adapter_weights = folder / "adapter_model.safetensors"
        state_path = folder / "trainer_state.pt"
        for path in (adapter_weights, state_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty epoch {epoch} checkpoint file: {path}")
        if (adapter_config.get("base_model_name_or_path") != "Qwen/Qwen3-VL-8B-Instruct"
                or adapter_config.get("r") != 16 or adapter_config.get("lora_alpha") != 32):
            raise ValueError(f"Epoch {epoch} adapter config differs from the frozen QLoRA setup")
        with safe_open(str(adapter_weights), framework="pt", device="cpu") as adapter_file:
            tensor_keys = adapter_file.keys()
            if not tensor_keys:
                raise ValueError(f"Epoch {epoch} safetensors file contains no tensors")
            nonfinite_tensors = []
            for key in tensor_keys:
                tensor = adapter_file.get_tensor(key)
                if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    nonfinite_tensors.append(key)
            if nonfinite_tensors:
                raise ValueError(f"Epoch {epoch} adapter has non-finite tensors: {nonfinite_tensors[:5]}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        expected_updates = 147 * epoch
        if (state.get("completed_epochs") != epoch or state.get("successful_updates") != expected_updates
                or state.get("scheduler", {}).get("last_epoch") != expected_updates
                or not all(key in state for key in ("optimizer", "rng", "python_rng", "torch_rng", "cuda_rng"))):
            raise ValueError(f"Epoch {epoch} trainer state is incomplete or scheduler/update counts diverge")
        optimizer_finite = all(
            not (isinstance(value, torch.Tensor) and value.is_floating_point()
                 and not torch.isfinite(value).all())
            for opt_state in state["optimizer"]["state"].values()
            for value in opt_state.values())
        if not optimizer_finite:
            raise ValueError(f"Epoch {epoch} optimizer state contains a non-finite value")
        h = history[epoch - 1]
        if (h.get("epoch") != epoch or h.get("successful_updates_this_epoch") != 147
                or h.get("successful_updates") != expected_updates
                or h.get("scheduler_steps_completed") != expected_updates
                or h.get("nonfinite_events_this_epoch") != 0
                or h.get("skipped_windows_this_epoch") != 0
                or h.get("discarded_samples_this_epoch") != 0
                or h.get("samples_used_for_updates_this_epoch") != 2338):
            raise ValueError(f"Epoch {epoch} training history counters do not match the requested run")
        checkpoint_audit[f"epoch_{epoch:02d}"] = {
            "adapter_config": adapter_config,
            "adapter_file": str(adapter_weights.relative_to(ROOT)),
            "adapter_bytes": adapter_weights.stat().st_size,
            "adapter_sha256": sha256(adapter_weights),
            "adapter_tensor_count": len(tensor_keys),
            "adapter_weights_finite": True,
            "trainer_state_file": str(state_path.relative_to(ROOT)),
            "trainer_state_bytes": state_path.stat().st_size,
            "completed_epochs": state["completed_epochs"],
            "successful_updates": state["successful_updates"],
            "scheduler_steps": state["scheduler"]["last_epoch"],
            "optimizer_state_finite": optimizer_finite,
            "history_row": h,
        }
        del state

    nonfinite_path = run_root / "nonfinite_events.jsonl"
    events = read_jsonl(nonfinite_path) if nonfinite_path.is_file() else []
    if events:
        raise ValueError("The stable continuation contains unexpected non-finite event records")
    return prediction_rows, prediction_audit, checkpoint_audit, run_config, events


def metrics_for_records(records, train_names):
    targets = [{"dish_id": row["dish_id"], "target": row["target"]} for row in records]
    predictions = [row.get("prediction") for row in records]
    numeric = evaluate_nutrition_predictions(predictions, targets)
    mass = fixed_mass_metrics(predictions, targets, train_names)
    raw = [row.get("raw_text", row.get("prediction_json", "")) for row in records]
    text = compute_structured_text_metrics(predictions, targets, raw)
    return {**numeric, **mass, **text}


def complete_table_row(label, source, records, metrics, diagnostics):
    row = {"model": label, "family": "B3", "samples": metrics["samples"],
           "source_prediction_file": str(source), "json_valid_rate": metrics["json_valid_rate"],
           "schema_compliance_rate": metrics["schema_compliance_rate"],
           "ingredient_precision": metrics["ingredient_precision"],
           "ingredient_recall": metrics["ingredient_recall"],
           "ingredient_f1": metrics["ingredient_f1"],
           "quality_weighted_recall": metrics["quality_weighted_recall"],
           "union_item_weight_mae_g": metrics["union_item_weight_mae_g"],
           "union_item_weight_mse_g2": metrics["union_item_weight_mse_g2"],
           "union_item_weight_pairs": metrics["union_item_weight_pairs"],
           "fixed_item_weight_mae_g": metrics["fixed_item_weight_mae_g"],
           "fixed_item_weight_mse_g2": metrics["fixed_item_weight_mse_g2"],
           "fixed_denominator_pairs": metrics["fixed_denominator_pairs"],
           "missed_ingredient_weight_g": metrics["missed_ingredient_weight_g"],
           "false_positive_weight_g": metrics["false_positive_weight_g"],
           "matched_ingredient_weight_abs_error_g": metrics["matched_ingredient_weight_abs_error_g"],
           "union_abs_error_total_g": metrics["union_item_weight_abs_error_total_g"]}
    for field in TEXT_FIELDS:
        row[field] = metrics[field]
    for field in NUTRITION_FIELDS:
        item = diagnostics["dish_fields"][field]
        row[f"{field}_mae"] = metrics["dish_mae"][field]
        row[f"{field}_mse"] = metrics["dish_mse"][field]
        row[f"{field}_PMAE_percent"] = item["PMAE_percent"]
        row[f"{field}_aggregate_bias_percent"] = item["aggregate_relative_bias_percent"]
        row[f"{field}_abs_error_median"] = item["absolute_error_median"]
        row[f"{field}_abs_error_p90"] = item["absolute_error_p90"]
        row[f"{field}_abs_error_p99"] = item["absolute_error_p99"]
        row[f"{field}_top1pct_MSE_share"] = item["top_1_percent_squared_error_share"]
    consistency = diagnostics["item_sum_minus_predicted_total_weight_g"]
    row["predicted_item_sum_vs_total_mean_abs_g"] = consistency["mean_absolute"]
    row["predicted_item_sum_vs_total_p90_abs_g"] = consistency["p90_absolute"]
    row["predicted_item_sum_within_10pct_rate"] = consistency["within_10_percent_of_predicted_total"]
    row["negative_item_weight_count"] = diagnostics["negative_item_weight_count"]
    row["dish_negative_value_count"] = sum(diagnostics["dish_fields"][field]["negative_count"] for field in NUTRITION_FIELDS)
    row["dish_value_above_train_max_count"] = sum(diagnostics["dish_fields"][field]["predictions_above_train_max"] for field in NUTRITION_FIELDS)
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    predictions, prediction_audit, checkpoint_audit, run_config, events = verify_artifacts()
    comparison = read_json(COMPARISON)
    calibration = read_json(CAL_DIAG)
    calibration_config = read_json(CAL_CONFIG)
    selected = comparison["selected_candidate"]
    if selected != "B3-Continue2-Stable-E1":
        raise ValueError(f"Unexpected frozen-rule winner: {selected}")

    vocab_payload = read_json(TRAIN_VOCAB)
    if vocab_payload.get("source_split") != "train":
        raise ValueError("The table vocabulary must be built from train only")
    train_names = set(vocab_payload["ingredient_names"])
    local_vocab = read_json(ROOT / "data/processed/nutrition5k_student/ingredient_vocab.json")
    if train_names != set(local_vocab["to_id"]):
        raise ValueError("Cloud and local training vocabularies differ")
    train_records = load_split((ROOT.parent / "annotations").resolve(), "train")
    if len(train_records) != 2338:
        raise ValueError(f"Expected 2,338 training rows for train-range diagnostics, got {len(train_records)}")

    source_paths = {
        "E4": NEW / "outputs/qwen3vl_inference/b3_continue2_stable_epoch01_bf16/val/predictions.jsonl",
        "E5": NEW / "outputs/qwen3vl_inference/b3_continue2_stable_epoch02_bf16/val/predictions.jsonl",
        "E4-OOF": OUT / "e4_calibration/b3_dish_calibration_oof_predictions.jsonl",
    }
    raw_labels = {"E4": "B3-Continue2-Stable-E1", "E5": "B3-Continue2-Stable-E2"}
    full_rows = list(csv.DictReader(OLD_COMPLETE_TABLE.open(encoding="utf-8-sig", newline="")))
    headers = list(full_rows[0])
    if any(row["model"] in {"B3-Continue2-Stable-E1", "B3-Continue2-Stable-E2", "B3-E4-dish-calibrated-OOF"}
           for row in full_rows):
        raise ValueError("The source complete table already contains this continuation; refusing duplicate append")

    new_rows = []
    recomputed = {}
    for short_label, source in source_paths.items():
        records = read_jsonl(source)
        if len(records) != 414 or len({row["dish_id"] for row in records}) != 414:
            raise ValueError(f"{short_label}: OOF/validation prediction count mismatch")
        metrics = metrics_for_records(records, train_names)
        diagnostics = numerical_integrity(short_label, records, train_records)
        label = raw_labels.get(short_label, "B3-E4-dish-calibrated-OOF")
        row = complete_table_row(label, source.relative_to(ROOT).as_posix(), records, metrics, diagnostics)
        recomputed[label] = {"metrics": metrics, "diagnostics": diagnostics}
        new_rows.append(row)

    for candidate in comparison["metrics"]:
        if candidate["label"] not in raw_labels.values():
            continue
        match = next(row for row in new_rows if row["model"] == candidate["label"])
        expected_values = {"ingredient_f1": candidate["ingredient_f1"],
                           "fixed_item_weight_mae_g": candidate["fixed_item_weight_mae_g"],
                           "CIDEr-D": candidate["text_metrics"]["CIDEr-D"]}
        for key, expected in expected_values.items():
            csv_value = float(match[key]) if match.get(key) not in (None, "") else math.nan
            if not math.isclose(csv_value, float(expected), rel_tol=1e-8, abs_tol=1e-9):
                raise ValueError(f"Merged table recompute mismatch for {candidate['label']} {key}")

    aligned_new_rows = [{header: row.get(header, "") for header in headers} for row in new_rows]
    with (OUT / "task2_final_complete_metrics_with_b3_continuation.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(full_rows + aligned_new_rows)
    with (OUT / "b3_continuation_complete_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        for old_row in full_rows:
            if old_row["model"] in {"B3-epoch03-BF16", "B3-dish-calibrated-OOF"}:
                writer.writerow(old_row)
        writer.writerows(aligned_new_rows)

    # The calibrated derivative is retained as a separately frozen numeric variant;
    # raw E4 remains the primary checkpoint/output.
    calibration["formal_test_decision"] = {
        "retain": True,
        "role": "secondary frozen dish-numeric inference variant; raw E4 remains the primary B3 output",
        "reason": "OOF dish MSE improves in all five fields; PMAE improves in four of five aggregate fields and generalizes consistently for calories/protein/fat, while carbohydrate PMAE and all text metrics decline.",
        "item_weights_changed": False,
        "test_split_read": False,
    }
    CAL_DIAG.write_text(json.dumps(calibration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    calibration_config["decision"] = calibration["formal_test_decision"]
    CAL_CONFIG.write_text(json.dumps(calibration_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    base_protocol = read_json(ROOT / "outputs/task2_final_acceptance/FROZEN_TASK2_TEST_PROTOCOL.json")
    protocol = copy.deepcopy(base_protocol)
    protocol["protocol_version"] = 2
    protocol["purpose"] = "Nutrition5k-student final test evaluation after B3 continuation and validation-only calibration freeze"
    protocol["status"] = "frozen candidates; test not run"
    protocol["test_split_read_during_this_phase"] = False
    b3 = protocol["models"]["B3"]
    b3.pop("adapter_equals_epoch_03_sha256", None)
    b3["adapter"] = "outputs/qwen3vl_qlora_continue2_stable/epoch_01"
    b3["adapter_sha256"] = checkpoint_audit["epoch_01"]["adapter_sha256"]
    b3["adapter_config_sha256"] = sha256(NEW / "outputs/qwen3vl_qlora_continue2_stable/epoch_01/adapter_config.json")
    b3["local_downloaded_adapter"] = "cloud_results/FoodLens_B3_Continue2_Stable_Results/outputs/qwen3vl_qlora_continue2_stable/epoch_01"
    b3["checkpoint_selection"] = {
        "candidate_pool": ["Epoch 3", "continuation Epoch 1 (E4)", "continuation Epoch 2 (E5)"],
        "rule": comparison["selection_rule"],
        "selected": selected,
        "equal_weight_geometric_score": comparison["metrics"][1]["normalized_composite_score"],
        "validation_samples": 414,
        "test_used_for_selection": False,
    }
    b3["dish_only_calibration"] = {
        "fit_source": "E4 validation predictions; five-fold OOF diagnostic followed by aggregate fit on all 414 validation predictions",
        "config": str(CAL_CONFIG.relative_to(ROOT).as_posix()),
        "scales": calibration_config["scales"],
        "source_checkpoint": "outputs/qwen3vl_qlora_continue2_stable/epoch_01",
        "item_weights_changed": False,
        "test_split_used_for_fit": False,
        "retained_as_secondary_frozen_variant": True,
    }
    b3["official_test_variants"] = {
        "primary_raw": {"name": "B3-E4-BF16-raw", "item_weights_changed": False,
                        "dish_numeric_calibration": False},
        "secondary_calibrated": {"name": "B3-E4-BF16-dish-calibrated", "item_weights_changed": False,
                                  "dish_numeric_calibration": True,
                                  "calibration_file": str(CAL_CONFIG.relative_to(ROOT).as_posix()),
                                  "calibration_method": "5-fold OOF diagnostic, then aggregate target_sum/prediction_sum fit on all 414 validation predictions for frozen test inference",
                                  "scales": calibration_config["scales"]},
    }
    protocol["test_selection_or_tuning"] = False
    protocol["b3_test_variants_are_preregistered"] = True
    protocol["test_evaluation_note"] = "Report both frozen B3-E4 raw and dish-calibrated outputs on the same 506 examples; do not choose between them from test results."
    (OUT / "FROZEN_TASK2_TEST_PROTOCOL_B3_FINAL.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    e3, e4, e5 = [next(row for row in comparison["metrics"] if row["label"] == key)
                  for key in ("B3-Epoch3-BF16", "B3-Continue2-Stable-E1", "B3-Continue2-Stable-E2")]
    cal_base = calibration["aggregate_cross_fitted"]["baseline"]
    cal_after = calibration["aggregate_cross_fitted"]["dish_only_calibrated"]
    pmae_labels = ["total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g"]
    lines = [
        "# B3 续训最终验收与任务二测试前冻结",
        "",
        "本地读取下载的续训产物，在固定 414 盘验证集完成审计、复算和校准诊断。没有读取正式测试集，没有训练或调参。",
        "",
        "## 产物完整性与训练结果",
        "",
        "E4/E5 Adapter、adapter config、optimizer/scheduler/RNG 状态、两轮日志及 414 条 BF16 预测均完整；E3/E4/E5 的预测 ID 和嵌入目标与同一验证清单一致。两轮各 147 次更新，共 294 次；非有限值事件、跳过窗口、丢弃样本均为 0。云端最后汇总阶段缺失 `scripts.summarize_task2_midterm`，已在本地用项目评价模块完成同口径复算。",
        "",
        "## 冻结规则下的 B3 候选比较",
        "",
        "JSON/Schema 必须 100%；先按食材 F1、固定分母重量 MAE、固定分母重量 MSE 与五项盘级 MSE 做 Pareto 筛选，再按对 E3 的等权几何平均比值选优。CIDEr-D 仅报告，不参与选模。三候选都在 Pareto 前沿；E4 的综合分最高，因此最终 checkpoint 冻结为 E4。",
        "",
        "| 候选 | F1 | 质量加权 Recall | 固定 MAE/MSE (g/g²) | Union MAE/MSE (g/g²) | 选模几何分 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in (e3, e4, e5):
        lines.append(f"| {item['label']} | {item['ingredient_f1']:.4f} | {item['quality_weighted_recall']:.4f} | {item['fixed_item_weight_mae_g']:.4f}/{item['fixed_item_weight_mse_g2']:.2f} | {item['union_item_weight_mae_g']:.2f}/{item['union_item_weight_mse_g2']:.2f} | {item['normalized_composite_score']:.4f} |")
    lines += [
        "",
        "| 候选 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | JSON/Schema | Precision/Recall/F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in (e3, e4, e5):
        tm = item["text_metrics"]
        lines.append(f"| {item['label']} | " + " | ".join(f"{tm[k]:.4f}" for k in TEXT_FIELDS)
                     + f" | {item['json_valid_rate']:.3f}/{item['schema_compliance_rate']:.3f}"
                     + f" | {item['ingredient_precision']:.4f}/{item['ingredient_recall']:.4f}/{item['ingredient_f1']:.4f} |")
    lines += [
        "",
        "| 候选 | 盘级字段 | MAE | MSE | PMAE |",
        "|---|---|---:|---:|---:|",
    ]
    for item in (e3, e4, e5):
        for field in NUTRITION_FIELDS:
            lines.append(f"| {item['label']} | {field} | {item['dish_mae'][field]:.3f} | {item['dish_mse'][field]:.3f} | {item['dish_PMAE_percent'][field]:.3f}% |")
    lines += [
        "",
        "误差分解（g 总量）E3/E4/E5 漏检重量：" + "/".join(f"{x['missed_ingredient_weight_g']:.1f}" for x in (e3,e4,e5))
        + "；误报重量：" + "/".join(f"{x['false_positive_weight_g']:.1f}" for x in (e3,e4,e5))
        + "；匹配食材绝对重量误差：" + "/".join(f"{x['matched_ingredient_weight_abs_error_g']:.1f}" for x in (e3,e4,e5)) + "。",
        "",
        "## E4 重新拟合的五折 OOF 盘级校准",
        "",
        "系数仅由 E4 的验证预测重新拟合。五个盘级 MSE 均下降；PMAE 在总重量、热量、蛋白、脂肪下降，碳水上升。跨折改善数：总重量 3/5、热量 5/5、蛋白 5/5、脂肪 4/5、碳水 2/5。校准后的 CIDEr-D 从 ",
        f"{cal_base['text_metrics']['CIDEr-D']:.4f} 降至 {cal_after['text_metrics']['CIDEr-D']:.4f}，因此保留校准为次级、预先登记的数值推理变体，原始 E4 仍是主输出。测试时同时保存两种输出，不能根据测试结果二选一。逐食材重量不校准；给总重量因子乘 item weight 会使 Union MAE/MSE 增加 {calibration['aggregate_cross_fitted']['coherent_mass_delta']['item_weight_MAE_g']:.2f} g / {calibration['aggregate_cross_fitted']['coherent_mass_delta']['item_weight_MSE_g2']:.1f} g²。",
        "",
        "| 盘级字段 | E4 原始 OOF PMAE | E4 校准 OOF PMAE | 差值 (百分点) | Full-val 测试系数 |",
        "|---|---:|---:|---:|---:|",
    ]
    scales = calibration["full_validation_scales_for_optional_frozen_test_config"]
    for field in pmae_labels:
        lines.append(f"| {field} | {cal_base['dish_PMAE_percent'][field]:.3f}% | {cal_after['dish_PMAE_percent'][field]:.3f}% | {calibration['aggregate_cross_fitted']['dish_only_delta'][field + '_PMAE_pp']:+.3f} | {scales[field]:.6f} |")
    lines += [
        "",
        "## 最终冻结与正式测试准备",
        "",
        f"- B3 主 checkpoint：`outputs/qwen3vl_qlora_continue2_stable/epoch_01`，Adapter SHA-256 `{checkpoint_audit['epoch_01']['adapter_sha256']}`。BF16、greedy deterministic、max_new_tokens=256、图像像素边界 200704/401408、推理 batch=4。",
        "- B3 主输出采用 E4 原始盘级数值；E4 校准版作为单独预登记分析变体，使用上表全验证集系数，仅作用于五个盘级字段，不动 items 重量。校准系数来自 E4，不复用 E3。",
        "- 正式测试统一使用原冻结的 506 个样本范围：B1 保持数值约束配置；B2 Zero-shot BF16；B3 E4 BF16（原始及校准两套预登记输出）；B4 保持冻结 checkpoint 和验证阈值 0.400。所有变体对同一测试样本集合生成结果，测试只计分，不选模、不调阈值、不改系数。",
        "- B1/B4 当前推理入口仍需确认具备固定 test split 与确认保护；现有冻结协议已记录此执行缺口。测试前补齐受保护入口并静态检查命令；本次没有读取测试清单或图片。",
        "",
        "## 文件",
        "",
        "- 全任务二更新完整指标表：`task2_final_complete_metrics_with_b3_continuation.csv`。",
        "- B3 三候选和 E4 校准 OOF 对照：`b3_continuation_complete_metrics.csv` 与 `comparison.json`。",
        "- 产物审计：`b3_continuation_artifact_audit.json`。",
        "- 校准诊断/参数/OOF 预测：`e4_calibration/diagnostic.json`、`e4_calibration/b3_dish_numeric_calibration.json`、`e4_calibration/b3_dish_calibration_oof_predictions.jsonl`。",
        "- 冻结测试协议：`FROZEN_TASK2_TEST_PROTOCOL_B3_FINAL.json`。",
        "- 旧的 E3 校准文件及原完整指标表均保留；本报告引用的 E4 校准从头计算。",
    ]
    (OUT / "B3_CONTINUATION_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit = {
        "split": "fixed 414-dish validation only; no test split read",
        "config": run_config,
        "predictions": prediction_audit,
        "checkpoints": checkpoint_audit,
        "training_history_rows": len(read_jsonl(NEW / "outputs/qwen3vl_qlora_continue2_stable/history.jsonl")),
        "nonfinite_events": events,
        "selected_raw_checkpoint": selected,
        "selected_equal_weight_geometric_score": comparison["metrics"][1]["normalized_composite_score"],
        "calibration_source_adapter": calibration_config.get("source_adapter"),
        "calibration_decision": calibration["formal_test_decision"],
        "test_split_read": False,
    }
    (OUT / "b3_continuation_artifact_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(OUT / "B3_CONTINUATION_FINAL_REPORT.md"),
                      "complete_table": str(OUT / "task2_final_complete_metrics_with_b3_continuation.csv"),
                      "b3_rows": len(aligned_new_rows) + 2,
                      "selected_checkpoint": selected,
                      "calibrated_variant_retained": True,
                      "test_read": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
