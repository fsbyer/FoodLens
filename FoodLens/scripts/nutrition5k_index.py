"""Read only the sample ID and image path from Nutrition5k JSONL annotations."""
from __future__ import annotations

import json
from pathlib import Path


def load_image_index(annotations_dir: Path, split: str) -> list[dict[str, str]]:
    """Load inference metadata without retaining target labels in memory."""
    path = Path(annotations_dir) / f"{split}.jsonl"
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parsed = json.loads(line)
        dish_id, image, actual_split = parsed.get("dish_id"), parsed.get("image"), parsed.get("split")
        if not isinstance(dish_id, str) or not dish_id or not isinstance(image, str) or not image:
            raise ValueError(f"Malformed {split} annotation index at line {line_number}")
        if actual_split != split:
            raise ValueError(f"Unexpected split={actual_split!r} at {path}:{line_number}")
        rows.append({"dish_id": dish_id, "image": image})
    return rows
