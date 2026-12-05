"""Promote the confirmed B3 freeze to the complete Task-2 test execution protocol."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    config_path = PROJECT / "configs/nutrition5k_final_test_freeze.json"
    audit_path = PROJECT / "outputs/final_task2_test/asset_check_test.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("ready_for_model_inference"):
        raise RuntimeError("The test split/image integrity audit has not passed")
    legacy_path = PROJECT / "outputs/task2_final_acceptance/b3_continuation_final/FROZEN_TASK2_TEST_PROTOCOL_B3_FINAL.json"
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    frozen_models = config["models"]
    frozen_models["B3-E4"]["checkpoint_selection"] = legacy["models"]["B3"]["checkpoint_selection"]
    frozen_models["B3-E4"]["official_test_variants"] = legacy["models"]["B3"]["official_test_variants"]
    protocol = {
        "protocol_version": 3,
        "purpose": "Nutrition5k-student formal test; prediction and scoring only",
        "status": "frozen candidates and scripts; formal test not run",
        "test_target_labels_used_for_selection_or_tuning": False,
        "test_manifest_and_image_integrity_checked": True,
        "test_integrity_audit": "outputs/final_task2_test/asset_check_test.json",
        "test_split": config["test_split"],
        "test_split_counts": audit["split_counts"],
        "test_sample_id_order_sha256": audit["test_id_order_sha256"],
        "same_scope_rule": config["sample_scope"],
        "models": frozen_models,
        "metrics": config["metrics"],
        "matching_and_failure_policy": {
            "ingredient_matching": "exact names; duplicate names aggregated",
            "invalid_json": "retained in the denominator; empty ingredients and zero numeric outputs",
            "missing_or_extra_predictions": "abort before scoring; no model-specific sample dropping",
            "PMAE": "sum(abs(pred-target))/sum(target)*100; report separately from per-sample MAPE",
            "test_labels": "score only; do not fit thresholds/calibration or select models"
        },
        "entry_points": {
            "local_b1_b4": "scripts/run_task2_local_test.ps1 -ConfirmTest",
            "cloud_b2_b3": "bash scripts/run_task2_qwen_test.sh",
            "cloud_predictions_archive": "outputs/final_task2_test/qwen_predictions_cloud.tar.gz",
            "local_final_score": "scripts/finalize_task2_test.ps1 -ConfirmTest",
            "unified_scorer": "scripts/summarize_task2_frozen_test.py"
        },
        "test_selection_or_tuning": False,
        "known_runner_gap": None,
        "remaining_external_dependency": (
            "AutoDL run is not performed in this preparation phase; its existing local Qwen cache and E4 Adapter must remain available. "
            "The original cloud model revision was not saved in training metadata; the runner uses local_files_only and records the loaded revision. "
            "Record that revision with the test results because a historical revision comparison cannot be performed locally."
        )
    }
    output = PROJECT / "outputs/final_task2_test/FROZEN_TASK2_TEST_PROTOCOL.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"protocol_file": str(output),
                      "status": protocol["status"],
                      "test_rows": audit["split_counts"]["test"],
                      "test_labels_used_for_selection_or_tuning": False,
                      "known_runner_gap": protocol["known_runner_gap"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
