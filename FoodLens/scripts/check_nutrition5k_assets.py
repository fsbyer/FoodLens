"""Check Nutrition5k split IDs and image availability without reading target values."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def _load_index(path: Path, expected_split: str):
    ids, rows, duplicates, bad_rows = [], [], [], []
    seen = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        dish_id, image, split = row.get("dish_id"), row.get("image"), row.get("split")
        if not isinstance(dish_id, str) or not dish_id or not isinstance(image, str) or not image:
            bad_rows.append({"line": line_no, "reason": "missing dish_id or image"})
            continue
        if split != expected_split:
            bad_rows.append({"line": line_no, "reason": f"split={split!r}"})
        if dish_id in seen:
            duplicates.append(dish_id)
        seen.add(dish_id)
        ids.append(dish_id)
        rows.append({"dish_id": dish_id, "image": image})
    return rows, duplicates, bad_rows


def check(args):
    annotations = args.annotations_dir.resolve()
    image_root = args.image_root.resolve()
    split_rows, split_ids, duplicate_ids, missing_images, unreadable_images = {}, {}, {}, {}, {}
    for split in ("train", "val", "test"):
        path = annotations / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows, duplicates, bad_rows = _load_index(path, split)
        if bad_rows:
            raise ValueError(f"Malformed {split} index rows: {bad_rows[:3]}")
        split_rows[split] = rows
        split_ids[split] = {row["dish_id"] for row in rows}
        duplicate_ids[split] = sorted(set(duplicates))
        absent, unreadable = [], []
        for row in rows:
            path = image_root.joinpath(*row["image"].replace("\\", "/").split("/"))
            if not path.is_file():
                absent.append(row["dish_id"])
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as exc:
                unreadable.append({"dish_id": row["dish_id"], "reason": type(exc).__name__})
        missing_images[split] = absent
        unreadable_images[split] = unreadable

    overlap = {}
    splits = ("train", "val", "test")
    for index, left in enumerate(splits):
        for right in splits[index + 1:]:
            overlap[f"{left}:{right}"] = sorted(split_ids[left] & split_ids[right])
    test_ids = [row["dish_id"] for row in split_rows["test"]]
    id_digest = hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest()
    freeze_path = args.freeze_config.resolve()
    freeze = json.loads(freeze_path.read_text(encoding="utf-8")) if freeze_path.is_file() else {}
    frozen_test = freeze.get("test_split", {})
    id_order_matches_freeze = (not frozen_test or
                               (id_digest == frozen_test.get("id_order_sha256")
                                and len(test_ids) == frozen_test.get("expected_samples")))
    result = {
        "purpose": "split and image integrity only; target values were not accessed",
        "split_counts": {split: len(split_rows[split]) for split in splits},
        "unique_id_counts": {split: len(split_ids[split]) for split in splits},
        "duplicate_ids": duplicate_ids,
        "cross_split_overlap_counts": {key: len(value) for key, value in overlap.items()},
        "cross_split_overlap_examples": {key: value[:5] for key, value in overlap.items() if value},
        "image_root": str(image_root),
        "missing_image_ids": missing_images,
        "unreadable_images": unreadable_images,
        "test_id_order_sha256": id_digest,
        "frozen_test_id_order_matches": id_order_matches_freeze,
        "expected_test_count": args.expected_test_count,
        "ready_for_model_inference": (
            len(split_rows["test"]) == args.expected_test_count
            and len(split_ids["test"]) == args.expected_test_count
            and not missing_images["test"] and not unreadable_images["test"]
            and not duplicate_ids["test"] and not any(overlap.values())
            and id_order_matches_freeze
        ),
    }
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ready_for_model_inference"]:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT.parent / "annotations")
    parser.add_argument("--image-root", type=Path, default=PROJECT.parent)
    parser.add_argument("--expected-test-count", type=int, default=506)
    parser.add_argument("--freeze-config", type=Path,
                        default=PROJECT / "configs/nutrition5k_final_test_freeze.json")
    parser.add_argument("--output", type=Path)
    check(parser.parse_args())


if __name__ == "__main__":
    main()
