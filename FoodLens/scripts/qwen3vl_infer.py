"""Run Qwen3-VL zero-shot or LoRA-adapter inference and shared evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from qwen3vl_cloud_common import MODEL_ID, evaluate_rows, image_path, load_model, load_processor, read_jsonl


def run(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test evaluation is locked until the model and evaluation protocol are frozen; pass --allow-test only then.")
    if args.split == "test" and not args.predictions_only:
        raise ValueError("Test predictions must be inference-only; local frozen tooling computes test metrics.")
    if args.split == "test" and args.quantized:
        raise ValueError("Frozen B2/B3 test inference is BF16, not quantized.")
    data_path = args.data_dir / f"{args.split}.jsonl"
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing {data_path}; run prepare_qwen3vl_data.py for this split first.")
    rows = read_jsonl(data_path)
    if args.split == "test" and args.predictions_only:
        required = ("dish_id", "split", "image", "prompt")
        if any(any(key not in row for key in required) for row in rows):
            raise ValueError("Test inference manifest is missing required image/prompt metadata")
        # Drop any labels before inference; the scoring process alone loads test targets.
        rows = [{key: row[key] for key in required} for row in rows]
    ids = [row.get("dish_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{args.split} manifest has missing or duplicate dish IDs")
    if any(row.get("split") != args.split for row in rows):
        raise ValueError(f"Manifest rows are not all labeled split={args.split!r}")
    if args.split == "test" and len(rows) != args.expected_test_samples:
        raise ValueError(f"Frozen test manifest expected {args.expected_test_samples} rows, got {len(rows)}")
    if args.split == "test":
        freeze = json.loads(args.freeze_config.read_text(encoding="utf-8"))
        expected = freeze["test_split"]
        digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        if len(ids) != expected["expected_samples"] or digest != expected["id_order_sha256"]:
            raise ValueError("Cloud test IDs or order do not match the frozen local test manifest")
        if args.run_name not in {"B2-ZeroShot", "B3-E4"}:
            raise ValueError("Test run name must identify one frozen B2/B3 candidate")
        frozen = freeze["models"][args.run_name]
        actual_adapter = str(args.adapter) if args.adapter else None
        if args.model_id != frozen["model_id"] or actual_adapter != frozen.get("adapter"):
            raise ValueError(f"Requested Qwen model/adapter does not match frozen {args.run_name}")
        if (args.quantized or not args.require_bf16 or args.min_pixels != frozen["min_pixels"]
                or args.max_pixels != frozen["max_pixels"]
                or args.max_new_tokens != frozen["max_new_tokens"]):
            raise ValueError(f"Requested Qwen precision/preprocessing/decoding differs from frozen {args.run_name}")
        if frozen.get("adapter_sha256"):
            adapter_file = Path(args.adapter) / "adapter_model.safetensors"
            if not adapter_file.is_file():
                raise FileNotFoundError(adapter_file)
            hasher = hashlib.sha256()
            with adapter_file.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    hasher.update(block)
            digest = hasher.hexdigest()
            if digest.lower() != frozen["adapter_sha256"].lower():
                raise ValueError("B3-E4 adapter hash does not match the frozen protocol")
    missing = []
    for row in rows:
        path = image_path(args.image_root, row["image"])
        if not path.is_file():
            missing.append(row["dish_id"])
            continue
        try:
            with Image.open(path) as source:
                source.verify()
        except Exception as exc:
            raise ValueError(f"Unusable image for {row['dish_id']}: {path} ({type(exc).__name__})") from exc
    if missing:
        raise FileNotFoundError(f"{len(missing)} {args.split} images missing; first IDs={missing[:5]}")
    model, dtype = load_model(args.model_id, quantized=args.quantized, adapter=args.adapter,
                              local_files_only=args.local_files_only)
    base_model_revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    if args.require_bf16 and dtype != torch.bfloat16:
        raise RuntimeError(f"Frozen B2/B3 inference requires BF16, selected dtype was {dtype}")
    processor = load_processor(args.model_id, min_pixels=args.min_pixels, max_pixels=args.max_pixels,
                               local_files_only=args.local_files_only)
    output_dir = args.output_dir / args.run_name / args.split
    started = time.perf_counter()
    metrics, _ = evaluate_rows(model, processor, rows, args.image_root, output_dir,
                               max_new_tokens=args.max_new_tokens,
                               predictions_only=args.predictions_only)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - started
    metadata = {"model_id": args.model_id, "adapter": str(args.adapter) if args.adapter else None,
                "quantized": args.quantized, "split": args.split, "samples": len(rows),
                "unique_ids": len(set(ids)), "predictions_only": args.predictions_only,
                "inference_seconds": inference_seconds,
                "samples_per_second": len(rows) / max(inference_seconds, 1e-9),
                "inference_dtype": str(dtype).replace("torch.", ""),
                "base_model_revision": base_model_revision,
                "preprocessing": {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels},
                "evaluation_batch_size": int(os.environ.get("QWEN_EVAL_BATCH_SIZE", "4")),
                "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
                "metrics": metrics}
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    summary = {"output_dir": str(output_dir), "split": args.split, "samples": len(rows),
               "unique_ids": len(set(ids)), "inference_seconds": inference_seconds,
               "base_model_revision": base_model_revision,
               "inference_dtype": str(dtype).replace("torch.", ""), "predictions_only": args.predictions_only}
    if metrics is not None:
        summary.update({"CIDEr-D": metrics["CIDEr-D"],
                        "ingredient_f1": metrics["ingredient_f1"],
                        "dish_mse": metrics["dish_mse"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data/cloud_qwen3vl")
    parser.add_argument("--image-root", type=Path, default=PROJECT.parent)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/qwen3vl_inference")
    parser.add_argument("--run-name", default="b2_zero_shot")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true",
                        help="Use only for the frozen final test evaluation, never for selection or tuning.")
    parser.add_argument("--predictions-only", action="store_true",
                        help="Write raw structured predictions without loading targets or calculating metrics.")
    parser.add_argument("--expected-test-samples", type=int, default=506)
    parser.add_argument("--freeze-config", type=Path,
                        default=PROJECT / "configs/nutrition5k_final_test_freeze.json")
    parser.add_argument("--require-bf16", action="store_true",
                        help="Fail if the loaded Qwen model would not run in BF16.")
    parser.add_argument("--local-files-only", action="store_true",
                        help="Do not attempt model or processor downloads; use the existing AutoDL cache.")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
