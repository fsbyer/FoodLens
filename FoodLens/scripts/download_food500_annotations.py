"""Download the two official Food-500 Cap annotation JSON files from GitHub."""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/aaronma2020/Food500-Cap/main"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/external/food500_cap/annotations")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("finetune_data.json", "evaluation_data.json"):
        destination = args.output_dir / name
        temporary = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(f"{BASE_URL}/{name}", headers={"User-Agent": "FoodLens-course-project"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        temporary.replace(destination)
        print(f"{name}: {destination.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
