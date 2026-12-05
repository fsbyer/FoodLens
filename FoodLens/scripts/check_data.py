"""Check source/derived Food-500 Cap records and load a Nutrition5k image batch."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
sys.path.insert(0, str(PROJECT))

import torch
from torch.utils.data import DataLoader
from foodlens.datasets.food500_cap import CaptionTrainDataset, collate_train, load_records
from foodlens.datasets.nutrition5k import Nutrition5kDataset, build_ingredient_vocab, load_jsonl
from foodlens.datasets.transforms import build_transforms
from foodlens.tokenizer import Vocabulary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", type=Path, default=WORKSPACE)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    args = parser.parse_args()
    root, project = args.workspace_root, args.project_root
    source = project / "data/external/food500_cap/annotations"
    official_train, official_test = load_records(source / "finetune_data.json"), load_records(source / "evaluation_data.json")
    processed = project / "data/processed/food500_cap"
    vocab = Vocabulary.load(processed / "vocab.json")
    train = [json.loads(line) for line in (processed / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
    train_transform, eval_transform = build_transforms(224)
    caption_sample = CaptionTrainDataset(train[:4], project / "data/external/food500_cap/images", vocab, eval_transform)
    caption_loader = DataLoader(caption_sample, batch_size=4, collate_fn=lambda rows: collate_train(rows, vocab.pad_id))
    caption_images, caption_tokens, _ = next(iter(caption_loader))

    nutrition_dir = root / "annotations"
    nutrition_records = {split: load_jsonl(nutrition_dir / f"{split}.jsonl") for split in ("train", "val", "test")}
    ingredient_vocab = build_ingredient_vocab(nutrition_records["train"])
    nutrition_dataset = Nutrition5kDataset(nutrition_records["train"][:4], root, ingredient_vocab, eval_transform)
    nutrition_batch = next(iter(DataLoader(nutrition_dataset, batch_size=4)))
    output = {"food500": {"official_train_pairs": len(official_train), "official_test_pairs": len(official_test),
                          "derived_train_pairs": len(train), "vocabulary_size": len(vocab.itos),
                          "caption_images_shape": list(caption_images.shape), "caption_tokens_shape": list(caption_tokens.shape)},
              "nutrition5k": {"split_sizes": {key: len(value) for key, value in nutrition_records.items()},
                              "train_ingredient_vocab_size": len(ingredient_vocab),
                              "image_shape": list(nutrition_batch["image"].shape),
                              "ingredient_target_shape": list(nutrition_batch["ingredient_targets"].shape),
                              "dish_target_shape": list(nutrition_batch["dish_targets"].shape)}}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
