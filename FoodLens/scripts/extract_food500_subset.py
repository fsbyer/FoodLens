"""Extract only images referenced by Food-500 Cap, preserving archive files."""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from foodlens.datasets.food500_cap import load_records, image_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=PROJECT / "data/external/food500_cap/images/ISIA_Food500.zip")
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT / "data/external/food500_cap/annotations")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/external/food500_cap/images")
    args = parser.parse_args()

    records = load_records(args.annotations_dir / "finetune_data.json") + load_records(args.annotations_dir / "evaluation_data.json")
    expected = sorted({row["filename"].replace("\\", "/") for row in records})
    with zipfile.ZipFile(args.archive) as archive:
        members = [name for name in archive.namelist() if not name.endswith("/")]
        by_suffix = {}
        for member in members:
            parts = PurePosixPath(member.replace("\\", "/")).parts
            if len(parts) >= 2:
                suffix = "/".join(parts[-2:]).casefold()
                by_suffix.setdefault(suffix, []).append(member)
        missing, ambiguous = [], []
        for filename in expected:
            matches = by_suffix.get(filename.casefold(), [])
            if len(matches) == 0:
                missing.append(filename)
                continue
            if len(matches) > 1:
                exact_class = [m for m in matches if PurePosixPath(m.replace("\\", "/")).as_posix().casefold().endswith(filename.casefold())]
                if len(exact_class) == 1:
                    matches = exact_class
                else:
                    ambiguous.append({"filename": filename, "matches": matches[:5]})
                    continue
            destination = image_path(args.output_dir, filename)
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(matches[0]) as source, destination.open("wb") as target:
                    target.write(source.read())
        result = {"requested_unique_images": len(expected), "missing_count": len(missing),
                  "ambiguous_count": len(ambiguous), "missing": missing[:100], "ambiguous": ambiguous[:20]}
    (args.output_dir / "extraction_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if missing or ambiguous:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
