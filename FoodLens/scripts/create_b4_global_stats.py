"""Build a B4 shared item-mass scale from teacher train records only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import build_ingredient_vocab, load_split
from foodlens.training.nutrition_objectives import build_b4_target_stats
from foodlens.training.train_a1 import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/b4_nutrition5k_student.yaml"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/processed/nutrition5k_student/b4_target_stats_global.json"))
    args = parser.parse_args()
    config = load_config(args.config)
    records = load_split(config["paths"]["annotations_dir"], "train")
    vocab = build_ingredient_vocab(records)
    stats = build_b4_target_stats(records, vocab, item_scale_mode="global")
    output = args.output if args.output.is_absolute() else PROJECT / args.output
    stats.save(output)
    report = {"source_split": "train", "training_records": len(records),
              "ingredient_classes": len(vocab), "item_scale_mode": stats.item_scale_mode,
              "shared_item_log_mean": stats.item_log_mean[0],
              "shared_item_log_std": stats.item_log_std[0], "output": str(output)}
    output.with_name("b4_global_stats_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
