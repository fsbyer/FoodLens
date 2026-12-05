"""Build the minimal AutoDL test-only patch and input archive (no model weights)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(args):
    freeze_path = PROJECT / "configs/nutrition5k_final_test_freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    annotation_path = PROJECT.parent / "annotations/test.jsonl"
    rows = [json.loads(line) for line in annotation_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row["dish_id"] for row in rows]
    digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    if len(rows) != freeze["test_split"]["expected_samples"] or digest != freeze["test_split"]["id_order_sha256"]:
        raise ValueError("Test manifest no longer matches the frozen count/ID order")
    image_root = PROJECT.parent
    missing = [row["image"] for row in rows if not image_root.joinpath(
        *row["image"].replace("\\", "/").split("/")).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot package test images; {len(missing)} missing")

    target_zip = args.output.resolve()
    target_zip.parent.mkdir(parents=True, exist_ok=True)
    deployment_root = PROJECT.parent / "cloud_deploy"
    deployment_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task2_test_bundle_", dir=deployment_root) as temp:
        stage = Path(temp)
        project_stage = stage / "FoodLens"
        qwen_data = project_stage / "data/cloud_qwen3vl"
        qwen_data.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            sys.executable, str(PROJECT / "scripts/prepare_qwen3vl_data.py"),
            "--annotations-dir", str(PROJECT.parent / "annotations"),
            "--output-dir", str(qwen_data), "--splits", "test", "--allow-test-manifest",
            "--prediction-only-manifest",
        ], cwd=PROJECT, check=True)
        test_manifest = qwen_data / "test.jsonl"
        manifest_rows = [json.loads(line) for line in test_manifest.read_text(encoding="utf-8").splitlines()
                         if line.strip()]
        if len(manifest_rows) != len(rows) or any("target_json" in row for row in manifest_rows):
            raise ValueError("Cloud test manifest must have every test row and must omit target labels")
        manifest_ids = [row.get("dish_id") for row in manifest_rows]
        if hashlib.sha256("\n".join(manifest_ids).encode("utf-8")).hexdigest() != digest:
            raise ValueError("Cloud manifest ID order differs from the frozen test set")
        for rel in (
            "scripts/qwen3vl_infer.py",
            "scripts/qwen3vl_cloud_common.py",
            "scripts/run_task2_qwen_test.sh",
            "configs/nutrition5k_final_test_freeze.json",
        ):
            source = PROJECT / rel
            destination = project_stage / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        for row in rows:
            relative = Path(*row["image"].replace("\\", "/").split("/"))
            source = image_root / relative
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        readme = project_stage / "TASK2_QWEN_TEST_RUNBOOK.md"
        readme.write_text(
            "# Task 2 Qwen test deployment\n\n"
            "This package contains only the frozen Qwen inference patch, target-free test ID/image/prompt manifest, and 506 test images. "
            "It does not include model weights, adapters, Python environments, training data, or training scripts.\n\n"
            "Unzip at `/root/autodl-tmp/B2_B3_AutoDL`, then run from `FoodLens`: `bash scripts/run_task2_qwen_test.sh`. "
            "The runner uses the existing local base-model cache and E4 adapter, requires BF16, writes prediction-only JSONL, "
            "and packages the raw predictions for download. It does not calculate metrics or read target values during generation.\n",
            encoding="utf-8")

        if target_zip.exists():
            target_zip.unlink()
        entries = []
        with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            for source in sorted(stage.rglob("*")):
                if source.is_file():
                    rel = source.relative_to(stage).as_posix()
                    archive.write(source, rel)
                    entries.append({"path": rel, "size_bytes": source.stat().st_size,
                                    "sha256": _sha256(source)})
    manifest = {"archive": str(target_zip), "archive_size_bytes": target_zip.stat().st_size,
                "sha256": _sha256(target_zip), "test_rows": len(rows),
                "test_images": len(rows), "test_id_order_sha256": digest,
                "contains_model_weights": False, "contains_training_data": False,
                "contains_test_labels": False,
                "notes": "The cloud bundle contains test IDs/images/prompts only; targets remain local for final scoring.",
                "entries": entries}
    manifest_path = target_zip.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "entries"},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "cloud_deploy/FoodLens_Task2_Qwen_Test_Bundle.zip")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
