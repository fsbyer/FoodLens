"""Create a reproducible, image-level validation split from official train annotations."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from foodlens.datasets.food500_cap import image_path, load_records, make_fixed_split
from foodlens.tokenizer import Vocabulary


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT / "data/external/food500_cap/annotations")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/processed/food500_cap")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--min-token-frequency", type=int, default=1)
    parser.add_argument("--require-images", action="store_true",
                        help="filter derived train/val to images currently present in the configured image root")
    parser.add_argument("--image-root", type=Path, default=PROJECT / "data/external/food500_cap/images")
    args = parser.parse_args()

    official_train = load_records(args.annotations_dir / "finetune_data.json")
    official_test = load_records(args.annotations_dir / "evaluation_data.json")
    test_images = {row["filename"] for row in official_test}
    train_test_overlap = {row["filename"] for row in official_train} & test_images
    train, val, train_images, val_images, _ = make_fixed_split(official_train, args.val_fraction, args.seed)
    missing_images = []
    if args.require_images:
        missing_images = [row for row in official_train if not image_path(args.image_root, row["filename"]).is_file()]
        available = {row["filename"] for row in official_train if image_path(args.image_root, row["filename"]).is_file()}
        train = [row for row in train if row["filename"] in available]
        val = [row for row in val if row["filename"] in available]
        train_images = sorted({row["filename"] for row in train})
        val_images = sorted({row["filename"] for row in val})

    out = args.output_dir
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "test.jsonl", official_test)
    vocab = Vocabulary.build((row["caption"] for row in train), args.min_token_frequency)
    vocab.save(out / "vocab.json")
    manifest = {
        "source": "aaronma2020/Food500-Cap",
        "official_train_annotation": "finetune_data.json",
        "official_test_annotation": "evaluation_data.json",
        "split_unit": "filename (image-level; all captions for an image stay together)",
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "official_train_pairs": len(official_train),
        "cached_official_train_pairs": len(official_train) - len(missing_images),
        "uncached_train_image_pairs": len(missing_images),
        "official_train_test_filename_overlap_images": sorted(train_test_overlap),
        "official_train_test_filename_overlap_retained": True,
        "official_train_unique_images": len(train_images) + len(val_images),
        "train_pairs": len(train),
        "train_images": len(train_images),
        "val_pairs": len(val),
        "val_images": len(val_images),
        "official_test_pairs": len(official_test),
        "official_test_unique_images": len(test_images),
        "train_filename_sha256": digest(train_images),
        "val_filename_sha256": digest(val_images),
        "test_filename_sha256": digest(sorted(test_images)),
        "test_used_for_model_selection": False,
        "vocabulary_size": len(vocab.itos),
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_jsonl(out / "uncached_train_images.jsonl", missing_images)
    print(json.dumps({key: manifest[key] for key in (
        "official_train_pairs", "cached_official_train_pairs", "uncached_train_image_pairs",
        "train_pairs", "train_images", "val_pairs", "val_images", "official_test_pairs",
        "official_test_unique_images", "test_used_for_model_selection", "vocabulary_size")}, indent=2))


if __name__ == "__main__":
    main()
