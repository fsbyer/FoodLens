"""Run Qwen3-VL zero-shot or LoRA-adapter inference and shared evaluation."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from qwen3vl_cloud_common import MODEL_ID, evaluate_rows, load_model, load_processor, read_jsonl


def run(args):
    if args.split == "test" and not args.allow_test:
        raise ValueError("Test evaluation is locked until the model and evaluation protocol are frozen; pass --allow-test only then.")
    data_path = args.data_dir / f"{args.split}.jsonl"
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing {data_path}; run prepare_qwen3vl_data.py for this split first.")
    rows = read_jsonl(data_path)
    model, dtype = load_model(args.model_id, quantized=args.quantized, adapter=args.adapter)
    processor = load_processor(args.model_id, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    output_dir = args.output_dir / args.run_name / args.split
    metrics, _ = evaluate_rows(model, processor, rows, args.image_root, output_dir,
                               max_new_tokens=args.max_new_tokens)
    metadata = {"model_id": args.model_id, "adapter": str(args.adapter) if args.adapter else None,
                "quantized": args.quantized, "split": args.split, "samples": len(rows),
                "inference_dtype": str(dtype).replace("torch.", ""),
                "preprocessing": {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels},
                "evaluation_batch_size": int(os.environ.get("QWEN_EVAL_BATCH_SIZE", "4")),
                "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
                "metrics": metrics}
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "split": args.split,
                      "samples": len(rows), "CIDEr-D": metrics["CIDEr-D"],
                      "ingredient_f1": metrics["ingredient_f1"],
                      "dish_mse": metrics["dish_mse"]}, ensure_ascii=False, indent=2))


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
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--quantized", action="store_true")
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
