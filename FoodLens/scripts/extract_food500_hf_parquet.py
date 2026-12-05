"""Audit and extract training images from the train-only Food500Cap Parquet mirror.

Official annotations remain the only label source. This script reads no mirror
test split and writes images only after every mirror metadata row is checked
against the official training JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO

PROJECT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT / "configs/food500_cap_mirror_lock.json"


def norm(value: str) -> str:
    value = value.translate(str.maketrans({"Æ": "AE", "æ": "ae", "Ø": "O", "ø": "o", "ß": "ss"}))
    return "".join(ch for ch in unicodedata.normalize("NFKD", value).casefold()
                   if not unicodedata.combining(ch))


def compact_caption(value: str) -> str:
    """Ignore punctuation and spacing only when auditing mirror serialization."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", value).casefold() if ch.isalnum())


def safe_filename(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe image filename in official annotation: {value!r}")
    return path.as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_batches(shards: list[Path], columns: list[str], batch_size: int = 256):
    row_offset = 0
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            for local_index, row in enumerate(batch.to_pylist()):
                yield row_offset + local_index, row
            row_offset += batch.num_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path,
                        default=PROJECT / "data/external/food500_cap/annotations/finetune_data.json")
    parser.add_argument("--shard-dir", type=Path,
                        default=PROJECT / "data/external/food500_cap/mirror_parquet")
    parser.add_argument("--image-root", type=Path,
                        default=PROJECT / "data/external/food500_cap/images")
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT / "data/external/food500_cap/images/hf_train_image_manifest.jsonl")
    args = parser.parse_args()

    shards = sorted(args.shard_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Parquet shards found in {args.shard_dir}")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    locked_names = [item["name"] for item in lock["shards"]]
    if [path.name for path in shards] != locked_names:
        raise ValueError("Parquet files do not match the locked training shard list")
    shard_info = []
    for path, expected in zip(shards, lock["shards"]):
        actual = {"name": path.name, "bytes": path.stat().st_size,
                  "sha256": sha256_file(path), "rows": pq.ParquetFile(path).metadata.num_rows}
        if actual["bytes"] != expected["bytes"] or actual["sha256"] != expected["sha256"] or actual["rows"] != expected["rows"]:
            raise ValueError(f"Parquet shard failed lock verification: {path.name}")
        shard_info.append(actual)
    if sum(item["rows"] for item in shard_info) != lock["rows"]:
        raise ValueError("Parquet shard row counts do not match the lock file")

    official = json.loads(args.annotations.read_text(encoding="utf-8"))
    official_by_norm = {}
    for row in official:
        key = norm(safe_filename(row["filename"]))
        if key in official_by_norm:
            raise ValueError(f"Official annotation has normalized filename collision: {row['filename']}")
        official_by_norm[key] = row

    metadata: dict[str, dict] = {}
    mismatch_rows = []
    duplicate_rows = []
    unknown_img_ids = []
    caption_format_variations = []
    scanned = 0
    for row_index, row in iter_batches(shards, ["img_id", "cat", "caption"]):
        scanned += 1
        img_id = row.get("img_id")
        if not img_id or norm(img_id) not in official_by_norm:
            unknown_img_ids.append({"row_idx": row_index, "img_id": img_id,
                                    "reason": "no_official_train_annotation"})
            continue
        source = official_by_norm[norm(img_id)]
        canonical = safe_filename(source["filename"])
        category_match = norm(source["cat"]) == norm(row.get("cat", ""))
        caption_match = norm(source["caption"]) == norm(row.get("caption", ""))
        caption_format_only = (not caption_match and
                               compact_caption(source["caption"]) == compact_caption(row.get("caption", "")))
        if not category_match or (not caption_match and not caption_format_only):
            mismatch_rows.append({"row_idx": row_index, "img_id": img_id,
                                  "filename": canonical, "reason": "category_or_caption_mismatch",
                                  "category_match": category_match, "caption_match": caption_match,
                                  "official_cat": source["cat"], "mirror_cat": row.get("cat"),
                                  "official_caption": source["caption"], "mirror_caption": row.get("caption")})
            continue
        if caption_format_only:
            caption_format_variations.append({"row_idx": row_index, "img_id": img_id,
                                              "filename": canonical,
                                              "official_caption": source["caption"],
                                              "mirror_caption": row.get("caption")})
        if canonical in metadata:
            duplicate_rows.append({"row_idx": row_index, "img_id": img_id,
                                   "filename": canonical, "reason": "duplicate_img_id"})
            continue
        metadata[canonical] = {"row_idx": row_index, "mirror_img_id": img_id,
                               "cat": source["cat"], "caption": source["caption"]}

    missing = [safe_filename(row["filename"]) for row in official
               if safe_filename(row["filename"]) not in metadata]
    audit_path = args.manifest.with_name("hf_train_image_audit.json")
    audit = {
        "mirror_repo": lock["repository"],
        "mirror_revision": lock["repository_revision"],
        "mirror_converted_ref": lock["converted_ref"],
        "mirror_split_read": "train",
        "official_annotation_source": "aaronma2020/Food500-Cap/finetune_data.json",
        "official_train_rows": len(official),
        "mirror_rows_scanned": scanned,
        "metadata_complete": scanned == lock["rows"],
        "matched_rows": len(metadata),
        "mismatch_rows": mismatch_rows,
        "duplicate_rows": duplicate_rows,
        "unknown_img_id_rows": unknown_img_ids,
        "caption_format_variation_rows": caption_format_variations,
        "official_train_rows_missing_from_mirror": missing,
        "test_rows_read": False,
        "all_accepted_rows_match_official": not mismatch_rows and not duplicate_rows,
        "all_scanned_mirror_rows_resolved": len(metadata) + len(unknown_img_ids) + len(mismatch_rows) + len(duplicate_rows) == scanned,
        "shards": shard_info,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if scanned != lock["rows"]:
        raise RuntimeError(f"Expected {lock['rows']} mirror rows, scanned {scanned}")
    if mismatch_rows or duplicate_rows:
        raise RuntimeError(f"Metadata audit failed: mismatches={len(mismatch_rows)}, duplicates={len(duplicate_rows)}; "
                           f"details saved to {audit_path}")
    args.image_root.mkdir(parents=True, exist_ok=True)
    extracted = []
    invalid_images = []
    for row_index, row in iter_batches(shards, ["img_id", "image"]):
        key = norm(row["img_id"])
        source = official_by_norm.get(key)
        if source is None:
            continue
        filename = safe_filename(source["filename"])
        if filename not in metadata or metadata[filename]["row_idx"] != row_index:
            continue
        image_bytes = row["image"].get("bytes") if row.get("image") else None
        if not isinstance(image_bytes, bytes):
            invalid_images.append({"row_idx": row_index, "filename": filename, "reason": "missing_image_bytes"})
            continue
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                image.verify()
            with Image.open(BytesIO(image_bytes)) as image:
                width, height = image.size
                image_format = image.format
        except Exception as exc:
            invalid_images.append({"row_idx": row_index, "filename": filename,
                                   "reason": f"invalid_image: {type(exc).__name__}: {exc}"})
            continue
        destination = args.image_root.joinpath(*filename.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(image_bytes)
        temporary.replace(destination)
        extracted.append({"row_idx": row_index, "filename": filename,
                          "mirror_img_id": row["img_id"], "cat": source["cat"],
                          "caption": source["caption"], "width": width, "height": height,
                          "image_format": image_format,
                          "image_sha256": hashlib.sha256(image_bytes).hexdigest()})

    extracted.sort(key=lambda row: row["row_idx"])
    args.manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in extracted),
                             encoding="utf-8")
    audit["images_extracted_and_verified"] = len(extracted)
    audit["invalid_images"] = invalid_images
    audit["all_accepted_images_valid"] = not invalid_images and len(extracted) == len(metadata)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if invalid_images or len(extracted) != len(metadata):
        raise RuntimeError(f"Image extraction incomplete: extracted={len(extracted)}, "
                           f"matched={len(metadata)}, invalid={len(invalid_images)}")
    print(json.dumps({
        "official_train_rows": audit["official_train_rows"],
        "mirror_rows_scanned": audit["mirror_rows_scanned"],
        "matched_rows": audit["matched_rows"],
        "unknown_img_id_rows": len(audit["unknown_img_id_rows"]),
        "caption_format_variation_rows": len(audit["caption_format_variation_rows"]),
        "official_train_rows_missing_from_mirror": len(audit["official_train_rows_missing_from_mirror"]),
        "images_extracted_and_verified": audit["images_extracted_and_verified"],
        "all_accepted_rows_match_official": audit["all_accepted_rows_match_official"],
        "all_accepted_images_valid": audit["all_accepted_images_valid"],
        "test_rows_read": audit["test_rows_read"],
    }, indent=2))


if __name__ == "__main__":
    main()
