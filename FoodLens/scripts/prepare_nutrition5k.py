"""Prepare B1/B4 vocabularies and numeric normalization from teacher train split only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import build_ingredient_vocab, load_split
from foodlens.datasets.nutrition_json import NutritionJsonTokenizer
from foodlens.training.nutrition_objectives import build_b4_target_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT.parent / "annotations")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/processed/nutrition5k_student")
    args = parser.parse_args()
    train_records = load_split(args.annotations_dir, "train")
    ingredient_vocab = build_ingredient_vocab(train_records)
    json_tokenizer = NutritionJsonTokenizer.from_train_records(train_records)
    target_stats = build_b4_target_stats(train_records, ingredient_vocab)
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_payload = {"version": 1, "source_split": "train", "names": list(ingredient_vocab),
                     "to_id": ingredient_vocab}
    (output_dir / "ingredient_vocab.json").write_text(
        json.dumps(vocab_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    json_tokenizer.save(output_dir / "b1_json_tokenizer.json")
    target_stats.save(output_dir / "b4_target_stats.json")
    summary = {"source": str(args.annotations_dir), "source_split": "train",
               "train_records": len(train_records), "ingredient_classes": len(ingredient_vocab),
               "b1_token_count": len(json_tokenizer.tokens),
               "files": ["ingredient_vocab.json", "b1_json_tokenizer.json", "b4_target_stats.json"],
               "validation_or_test_read": False}
    (output_dir / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
