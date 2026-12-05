"""Download official ISIA Food-500 archives with resumable HTTP range requests."""
from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "http://123.57.42.89/Dataset_ict/ISIA_Food500_Dir/dataset"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"already present: {destination.name} ({destination.stat().st_size:,} bytes)")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    subprocess.run(["curl.exe", "-L", "--fail", "--retry", "3", "--retry-all-errors",
                    "-C", "-", "--output", str(partial), url], check=True)
    partial.replace(destination)
    print(f"{destination.name}: {destination.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "data/external/food500_cap/images")
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    parser.add_argument("--download-full-archive", action="store_true",
                        help="download all 10 x 4 GiB split volumes plus the final ZIP volume")
    args = parser.parse_args()
    names = [f"ISIA_Food500.z{i:02d}" for i in range(1, 11)] + ["ISIA_Food500.zip", "metadata_ISIAFood_500.zip"]
    volumes = []
    for filename in names:
        url = f"{args.base_url.rstrip('/')}/{filename}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=20) as response:
                size = int(response.headers.get("Content-Length", 0))
                volumes.append({"filename": filename, "size_bytes": size, "status": response.status})
        except Exception as exc:
            volumes.append({"filename": filename, "error": str(exc)})
    total = sum(row.get("size_bytes", 0) for row in volumes if row["filename"] != "metadata_ISIAFood_500.zip")
    report = {"provider": "VIPL / ISIA Food-500 official resource server", "base_url": args.base_url,
              "volumes": volumes, "data_archive_bytes": total,
              "downloaded_full_archive": bool(args.download_full_archive)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "isia_volume_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"volumes": [{"filename": row["filename"], "size_bytes": row.get("size_bytes"), "error": row.get("error")} for row in volumes],
                      "data_archive_bytes": total}, indent=2))
    if not args.download_full_archive:
        print("Probe only. Use --download-full-archive to fetch all split volumes.")
        return
    for filename in names:
        download(f"{args.base_url.rstrip('/')}/{filename}", args.output_dir / filename)
if __name__ == "__main__":
    main()
