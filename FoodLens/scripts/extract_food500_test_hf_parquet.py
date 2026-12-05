"""Match mirror test images to official test annotations and verify image bytes.

This script performs data integrity checks only: it does not run caption metrics,
model selection, or tuning on the test split. The test image cache is separate
from the train/validation image cache so colliding paths cannot overwrite files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from io import BytesIO
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT / "configs/food500_cap_test_mirror_lock.json"


def norm(value: str) -> str:
    value = value.translate(str.maketrans({"Æ": "AE", "æ": "ae", "Ø": "O", "ø": "o",
                                          "ß": "ss", "Ł": "L", "ł": "l"}))
    return "".join(ch for ch in unicodedata.normalize("NFKD", value).casefold()
                   if not unicodedata.combining(ch))


def compact_caption(value: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", value).casefold() if ch.isalnum())


def safe_filename(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe filename: {value!r}")
    return path.as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_batches(shards: list[Path], columns: list[str], batch_size: int = 128):
    row_offset = 0
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            for local_index, row in enumerate(batch.to_pylist()):
                yield row_offset + local_index, row
            row_offset += batch.num_rows


def mirror_filename(row: dict) -> str:
    image = row.get("image") or {}
    path = (image.get("path") or "").replace("\\", "/")
    if not path:
        return ""
    if "/" not in path:
        path = f"{row.get('cat', '')}/{path}"
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path,
                        default=PROJECT / "data/external/food500_cap/annotations/evaluation_data.json")
    parser.add_argument("--shard-dir", type=Path,
                        default=PROJECT / "data/external/food500_cap/mirror_test_parquet")
    parser.add_argument("--image-root", type=Path,
                        default=PROJECT / "data/external/food500_cap/test_images")
    args = parser.parse_args()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    shards = sorted(args.shard_dir.glob("*.parquet"))
    if [path.name for path in shards] != [item["name"] for item in lock["shards"]]:
        raise ValueError("Test Parquet shards do not match the locked file list")
    shard_info = []
    for path, expected in zip(shards, lock["shards"]):
        actual = {"name": path.name, "bytes": path.stat().st_size,
                  "sha256": sha256_file(path), "rows": pq.ParquetFile(path).metadata.num_rows}
        if any(actual[key] != expected[key] for key in ("bytes", "sha256", "rows")):
            raise ValueError(f"Test Parquet shard failed lock verification: {path.name}")
        shard_info.append(actual)
    if sum(item["rows"] for item in shard_info) != lock["rows"]:
        raise ValueError("Test Parquet row count does not match the lock file")

    official = json.loads(args.annotations.read_text(encoding="utf-8"))
    official_by_path = {}
    for row in official:
        canonical = safe_filename(row["filename"])
        key = norm(canonical)
        if key in official_by_path:
            raise ValueError(f"Duplicate normalized official test filename: {canonical}")
        official_by_path[key] = row

    matched = {}
    unknown_rows, category_mismatches, caption_mismatches, duplicates, caption_variations = [], [], [], [], []
    scanned = 0
    for row_index, row in iter_batches(shards, ["image", "cat", "caption"]):
        scanned += 1
        mirror_id = mirror_filename(row)
        key = norm(mirror_id) if mirror_id else ""
        source = official_by_path.get(key)
        if source is None:
            unknown_rows.append({"row_idx": row_index, "mirror_image_path": mirror_id,
                                 "category": row.get("cat"), "reason": "no_official_test_annotation"})
            continue
        canonical = safe_filename(source["filename"])
        category_match = norm(source["cat"]) == norm(row.get("cat", ""))
        caption_match = norm(source["caption"]) == norm(row.get("caption", ""))
        caption_format_only = (not caption_match and
                               compact_caption(source["caption"]) == compact_caption(row.get("caption", "")))
        if not category_match:
            category_mismatches.append({"row_idx": row_index, "filename": canonical,
                                        "official_cat": source["cat"], "mirror_cat": row.get("cat")})
            continue
        if not caption_match and not caption_format_only:
            caption_mismatches.append({"row_idx": row_index, "filename": canonical,
                                       "official_caption": source["caption"],
                                       "mirror_caption": row.get("caption")})
        if canonical in matched:
            duplicates.append({"row_idx": row_index, "filename": canonical, "reason": "duplicate_filename"})
            continue
        if caption_format_only:
            caption_variations.append({"row_idx": row_index, "filename": canonical,
                                       "official_caption": source["caption"],
                                       "mirror_caption": row.get("caption")})
        matched[canonical] = {"row_idx": row_index, "filename": canonical,
                              "mirror_image_path": mirror_id, "mirror_cat": row.get("cat"),
                              "official_cat": source["cat"], "official_caption": source["caption"]}

    missing_official = [safe_filename(row["filename"]) for row in official
                        if safe_filename(row["filename"]) not in matched]
    audit = {
        "mirror_repo": lock["repository"], "mirror_revision": lock["repository_revision"],
        "mirror_split_read": lock["split"],
        "official_annotation_source": "aaronma2020/Food500-Cap/evaluation_data.json",
        "official_test_rows": len(official), "mirror_rows_expected": lock["rows"],
        "mirror_rows_scanned": scanned, "metadata_complete": scanned == lock["rows"],
        "matched_rows": len(matched), "unknown_mirror_rows": unknown_rows,
        "category_mismatch_rows": category_mismatches,
        "caption_mismatch_rows": caption_mismatches, "duplicate_rows": duplicates,
        "caption_format_variations": caption_variations,
        "official_test_paths_without_matched_image": missing_official,
        "test_metrics_computed": False, "test_used_for_model_selection": False,
        "shards": shard_info,
    }
    audit_path = args.image_root / "hf_test_image_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if scanned != lock["rows"] or category_mismatches or duplicates:
        raise RuntimeError(f"Test metadata audit found issues; see {audit_path}")

    args.image_root.mkdir(parents=True, exist_ok=True)
    extracted, invalid_images = [], []
    for row_index, row in iter_batches(shards, ["image", "cat"]):
        mirror_id = mirror_filename(row)
        source = official_by_path.get(norm(mirror_id)) if mirror_id else None
        if source is None:
            continue
        filename = safe_filename(source["filename"])
        if filename not in matched or matched[filename]["row_idx"] != row_index:
            continue
        data = (row.get("image") or {}).get("bytes")
        if not isinstance(data, bytes):
            invalid_images.append({"row_idx": row_index, "filename": filename, "reason": "missing_image_bytes"})
            continue
        try:
            with Image.open(BytesIO(data)) as image:
                image.verify()
            with Image.open(BytesIO(data)) as image:
                width, height, image_format = image.width, image.height, image.format
        except Exception as exc:
            invalid_images.append({"row_idx": row_index, "filename": filename,
                                   "reason": f"invalid_image: {type(exc).__name__}: {exc}"})
            continue
        destination = args.image_root.joinpath(*filename.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)
        extracted.append({"row_idx": row_index, "filename": filename,
                          "mirror_image_path": mirror_id, "cat": source["cat"],
                          "caption": source["caption"], "width": width, "height": height,
                          "image_format": image_format,
                          "image_sha256": hashlib.sha256(data).hexdigest()})

    extracted.sort(key=lambda item: item["row_idx"])
    manifest_path = args.image_root / "hf_test_image_manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in extracted),
                             encoding="utf-8")
    audit["images_extracted_and_verified"] = len(extracted)
    audit["invalid_images"] = invalid_images
    audit["all_matched_images_valid"] = not invalid_images and len(extracted) == len(matched)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if invalid_images or len(extracted) != len(matched):
        raise RuntimeError(f"Test image extraction incomplete; see {audit_path}")
    print(json.dumps({
        "official_test_rows": len(official), "mirror_rows_scanned": scanned,
        "matched_rows": len(matched), "unmatched_official_test_images": len(missing_official),
        "unknown_mirror_rows": len(unknown_rows), "caption_format_variations": len(caption_variations),
        "caption_mismatch_rows": len(caption_mismatches),
        "images_extracted_and_verified": len(extracted), "all_matched_images_valid": audit["all_matched_images_valid"],
        "test_metrics_computed": False, "test_used_for_model_selection": False,
    }, indent=2))


if __name__ == "__main__":
    main()
