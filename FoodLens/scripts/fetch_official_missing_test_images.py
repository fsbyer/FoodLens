"""Range-extract only test images missing from the third-party mirror.

The official ISIA Food-500 ZIP is split across ten 4 GiB volumes and a final
volume. This script reads the final ZIP directory and fetches only requested
members; it does not download the full image archive.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import urllib.request
import zlib
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE_BASE = "http://123.57.42.89/Dataset_ict/ISIA_Food500_Dir/dataset/ISIA_Food500"
EXPECTED_FINAL_SIZE = 636_880_932
MISSING = ["Corn_dog/Corn_dog_0093.jpg", "Corn_dog/Corn_dog_0097.jpg"]
EOCD_SIGNATURE = b"PK\x05\x06"
ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
ZIP64_EOCD_SIGNATURE = b"PK\x06\x06"
CENTRAL_SIGNATURE = b"PK\x01\x02"
LOCAL_SIGNATURE = b"PK\x03\x04"


def volume_url(disk_number: int) -> str:
    return f"{ARCHIVE_BASE}.z{disk_number + 1:02d}" if disk_number < 10 else f"{ARCHIVE_BASE}.zip"


def head(url: str) -> dict:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return {"bytes": int(response.headers["Content-Length"]),
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified")}


def read_range(url: str, start: int, end: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 206:
            raise RuntimeError(f"Server ignored range {start}-{end}: HTTP {response.status}")
        content_range = response.headers.get("Content-Range", "")
        if not content_range.startswith(f"bytes {start}-{end}/"):
            raise RuntimeError(f"Unexpected Content-Range: {content_range}")
        data = response.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f"Short range read at {start}-{end}: received {len(data)} bytes")
    return data


def locate_central_directory(final_size: int) -> tuple[int, int, int]:
    final_url = volume_url(10)
    tail_start = max(0, final_size - 65_557)
    tail = read_range(final_url, tail_start, final_size - 1)
    eocd_pos = tail.rfind(EOCD_SIGNATURE)
    locator_pos = tail.rfind(ZIP64_LOCATOR_SIGNATURE, 0, eocd_pos)
    if eocd_pos < 0 or locator_pos < 0:
        raise RuntimeError("Could not locate ZIP64 end records in final archive volume")
    disk_with_eocd, eocd64_offset, disk_count = struct.unpack_from("<LQL", tail, locator_pos + 4)
    if disk_with_eocd != 10 or disk_count != 11:
        raise RuntimeError(f"Unexpected split archive layout: disk={disk_with_eocd}, disks={disk_count}")
    record = read_range(final_url, eocd64_offset, eocd64_offset + 55)
    values = struct.unpack("<4sQ2H2L4Q", record)
    signature, _record_size, _made, _needed, disk, cd_disk, _entries_disk, entries, cd_size, cd_offset = values
    if signature != ZIP64_EOCD_SIGNATURE or disk != 10 or cd_disk != 10:
        raise RuntimeError("ZIP64 central directory is not fully located in the final volume")
    return cd_offset, cd_size, entries


def parse_extra_zip64(extra: bytes, file_size: int, compressed_size: int,
                      local_offset: int, disk_number: int):
    cursor = 0
    while cursor + 4 <= len(extra):
        kind, length = struct.unpack_from("<HH", extra, cursor)
        cursor += 4
        value = extra[cursor:cursor + length]
        cursor += length
        if kind != 0x0001:
            continue
        offset = 0
        if file_size == 0xFFFFFFFF:
            file_size = struct.unpack_from("<Q", value, offset)[0]
            offset += 8
        if compressed_size == 0xFFFFFFFF:
            compressed_size = struct.unpack_from("<Q", value, offset)[0]
            offset += 8
        if local_offset == 0xFFFFFFFF:
            local_offset = struct.unpack_from("<Q", value, offset)[0]
            offset += 8
        if disk_number == 0xFFFF:
            disk_number = struct.unpack_from("<L", value, offset)[0]
        break
    return file_size, compressed_size, local_offset, disk_number


def find_member(directory: bytes, member_suffix: str, expected_entries: int) -> dict:
    cursor = 0
    entries = 0
    category_samples = []
    nearby_samples = []
    target_stem = member_suffix.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    try:
        target_number = int(target_stem.rsplit("_", 1)[-1])
    except ValueError:
        target_number = None
    while cursor + 46 <= len(directory) and directory[cursor:cursor + 4] == CENTRAL_SIGNATURE:
        fields = struct.unpack_from("<4s4B4HL2L5H2L", directory, cursor)
        filename_length, extra_length, comment_length = fields[12:15]
        total_length = 46 + filename_length + extra_length + comment_length
        filename_bytes = directory[cursor + 46:cursor + 46 + filename_length]
        encoding = "utf-8" if fields[5] & 0x800 else "cp437"
        filename = filename_bytes.decode(encoding)
        if "Corn_dog" in filename and filename.lower().endswith(".jpg") and len(category_samples) < 20:
            category_samples.append(filename)
        if (target_number is not None and "/images/Corn_dog/" in filename and
                filename.lower().endswith(".jpg")):
            try:
                number = int(filename.rsplit("_", 1)[-1].split(".", 1)[0])
                if abs(number - target_number) <= 5:
                    nearby_samples.append(filename)
            except ValueError:
                pass
        extra_start = cursor + 46 + filename_length
        extra = directory[extra_start:extra_start + extra_length]
        file_size, compressed_size, local_offset, disk_number = parse_extra_zip64(
            extra, fields[11], fields[10], fields[18], fields[15])
        if filename.endswith(f"/images/{member_suffix}"):
            return {"member": filename, "disk_number": disk_number,
                    "local_offset": local_offset, "compressed_size": compressed_size,
                    "file_size": file_size, "compression": fields[6], "crc32": fields[9]}
        cursor += total_length
        entries += 1
    if entries < expected_entries and cursor < len(directory):
        raise RuntimeError(f"Central directory ended after {entries} entries, expected {expected_entries}")
    return {"not_found": True, "nearby_members": nearby_samples,
            "category_examples": category_samples, "central_entries_scanned": entries,
            "central_entries_expected": expected_entries}


def extract_member(member: dict, volume_sizes: list[int]) -> bytes:
    disk = member["disk_number"]
    url = volume_url(disk)
    header = read_range(url, member["local_offset"], member["local_offset"] + 29)
    values = struct.unpack("<4s5H3L2H", header)
    if values[0] != LOCAL_SIGNATURE:
        raise RuntimeError(f"Bad local file header on disk {disk} at {member['local_offset']}")
    filename_length, extra_length = values[-2:]
    data_offset = member["local_offset"] + 30 + filename_length + extra_length
    end_offset = data_offset + member["compressed_size"]
    if end_offset > volume_sizes[disk]:
        raise RuntimeError("Image payload crosses a ZIP volume boundary; unsupported for this small image")
    compressed = read_range(url, data_offset, end_offset - 1)
    if member["compression"] == 0:
        data = compressed
    elif member["compression"] == 8:
        data = zlib.decompress(compressed, -15)
    else:
        raise RuntimeError(f"Unsupported compression method: {member['compression']}")
    if len(data) != member["file_size"] or (zlib.crc32(data) & 0xFFFFFFFF) != member["crc32"]:
        raise RuntimeError(f"Extracted member failed size/CRC check: {member['member']}")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path,
                        default=PROJECT / "data/external/food500_cap/annotations/evaluation_data.json")
    parser.add_argument("--image-root", type=Path,
                        default=PROJECT / "data/external/food500_cap/test_images")
    args = parser.parse_args()

    volume_info = [head(volume_url(disk)) for disk in range(11)]
    if volume_info[-1]["bytes"] != EXPECTED_FINAL_SIZE:
        raise RuntimeError("Official final archive volume size changed; inspect provenance before continuing")
    cd_offset, cd_size, cd_entries = locate_central_directory(volume_info[-1]["bytes"])
    if cd_offset + cd_size > volume_info[-1]["bytes"]:
        raise RuntimeError("Central directory range is outside the final volume")
    directory_cache = PROJECT / "data/cache/food500_official_central_directory.bin"
    if directory_cache.is_file() and directory_cache.stat().st_size == cd_size:
        directory = directory_cache.read_bytes()
    else:
        directory = read_range(volume_url(10), cd_offset, cd_offset + cd_size - 1)
        directory_cache.parent.mkdir(parents=True, exist_ok=True)
        directory_cache.write_bytes(directory)

    official = json.loads(args.annotations.read_text(encoding="utf-8"))
    official_rows = {row["filename"]: row for row in official}
    manifest = []
    absent_from_source = []
    for filename in MISSING:
        row = official_rows.get(filename)
        if row is None:
            raise RuntimeError(f"Requested path not found in official Food-500 Cap test annotations: {filename}")
        member = find_member(directory, filename, cd_entries)
        if member.get("not_found"):
            absent_from_source.append({"filename": filename, **member})
            continue
        data = extract_member(member, [volume["bytes"] for volume in volume_info])
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            width, height, image_format = image.width, image.height, image.format
        destination = args.image_root.joinpath(*filename.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)
        manifest.append({"filename": filename, "archive_member": member["member"],
                         "archive_volume": Path(volume_url(member["disk_number"])).name,
                         "official_caption": row["caption"], "image_bytes": len(data),
                         "width": width, "height": height, "image_format": image_format,
                         "image_sha256": hashlib.sha256(data).hexdigest(), "image_verified": True})

    args.image_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.image_root / "official_archive_backfill.jsonl"
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest),
                             encoding="utf-8")
    audit_path = args.image_root / "hf_test_image_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    all_paths_present = all(args.image_root.joinpath(*row["filename"].split("/")).is_file()
                            for row in official)
    audit["official_archive_backfill"] = {
        "archive_base_url": ARCHIVE_BASE, "archive_volumes": volume_info,
        "central_directory_entries": cd_entries, "central_directory_bytes": cd_size,
        "official_source": "ISIA Food-500 image archive referenced by the Food-500 Cap official repository",
        "images_extracted": len(manifest), "manifest": manifest_path.name,
        "requested_paths_absent_from_source_archive": absent_from_source,
        "full_archive_downloaded": False,
        "test_metrics_computed": False, "test_used_for_model_selection": False,
    }
    audit["official_test_images_present"] = sum(
        args.image_root.joinpath(*row["filename"].split("/")).is_file() for row in official)
    audit["official_test_images_expected"] = len(official)
    audit["all_official_test_images_present"] = all_paths_present
    audit["official_test_paths_without_matched_image"] = [
        row["filename"] for row in official
        if not args.image_root.joinpath(*row["filename"].split("/")).is_file()]
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"official_test_images_present": audit["official_test_images_present"],
                      "official_test_images_expected": audit["official_test_images_expected"],
                      "all_official_test_images_present": all_paths_present,
                      "requested_paths_absent_from_source_archive": absent_from_source,
                      "backfilled": manifest, "audit": str(audit_path)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
