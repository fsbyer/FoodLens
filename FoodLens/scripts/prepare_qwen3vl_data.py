"""Prepare cloud-only Qwen3-VL JSONL manifests from the teacher splits."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import build_ingredient_vocab, load_split
from scripts.nutrition5k_index import load_image_index


def _prompt(ingredient_names):
    names = ", ".join(ingredient_names)
    return (
        "Inspect the food image and produce one structured meal record. "
        "Return exactly one valid JSON object and no Markdown or explanation. "
        "Use this schema: {\"items\":[{\"name\":string,\"weight_g\":number}],"
        "\"total_weight_g\":number,\"total_calories_kcal\":number,"
        "\"protein_g\":number,\"fat_g\":number,\"carbohydrate_g\":number}. "
        "Mass units are grams and energy unit is kilocalories. Numeric values must be finite and nonnegative. "
        "List visible ingredients separately; do not replace the meal with a dish title. "
        "Use ingredient names from this training-set vocabulary when applicable: " + names + "."
    )


def prepare(args):
    if "test" in args.splits and not args.allow_test_manifest:
        raise ValueError("Preparing a test manifest requires --allow-test-manifest after the experiment is frozen")
    annotation_dir = args.annotations_dir.resolve()
    output_dir = args.output_dir.resolve()
    train_records = load_split(annotation_dir, "train")
    ingredient_vocab = build_ingredient_vocab(train_records)
    names = sorted(ingredient_vocab)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ingredient_vocab_train.json").write_text(
        json.dumps({"source_split": "train", "ingredient_names": names}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    prompt = _prompt(names)
    summaries = {}
    for split in args.splits:
        rows = (load_image_index(annotation_dir, split)
                if args.prediction_only_manifest and split == "test"
                else load_split(annotation_dir, split))
        destination = output_dir / f"{split}.jsonl"
        with destination.open("w", encoding="utf-8") as stream:
            for row in rows:
                manifest_row = {"dish_id": row["dish_id"], "split": split,
                                "image": row["image"], "prompt": prompt}
                if "target" in row:
                    manifest_row["target_json"] = json.dumps(row["target"], ensure_ascii=False,
                                                             separators=(",", ":"))
                stream.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
        summaries[split] = {"samples": len(rows), "manifest": destination.name}
    report = {"source": "Nutrition5k-student annotations", "output_dir": ".",
              "train_only_prompt_vocabulary": len(names), "split_rows": summaries,
              "note": "Test is excluded by default; explicitly prepare it only for the frozen final evaluation."}
    (output_dir / "manifest_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT.parent / "annotations")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/cloud_qwen3vl")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        default=("train", "val"))
    parser.add_argument("--allow-test-manifest", action="store_true",
                        help="Only after freezing all model/config/metric choices; permits reading test annotations.")
    parser.add_argument("--prediction-only-manifest", action="store_true",
                        help="For test deployment, include IDs/images/prompts but omit test target labels.")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
