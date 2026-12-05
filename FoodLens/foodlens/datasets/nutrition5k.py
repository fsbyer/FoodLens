"""Read-only adapter for the teacher-provided Nutrition5k-student JSONL data."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

NUTRITION_FIELDS = ("total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_split(annotations_dir: str | Path, split: str) -> list[dict]:
    """Load one teacher-provided split and verify its row-level split labels."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown Nutrition5k-student split: {split}")
    rows = load_jsonl(Path(annotations_dir) / f"{split}.jsonl")
    for index, row in enumerate(rows):
        if row.get("split") != split:
            raise ValueError(f"Row {index} in {split}.jsonl has split={row.get('split')!r}")
        if not {"dish_id", "image", "target"} <= row.keys():
            raise ValueError(f"Row {index} in {split}.jsonl has an incomplete schema")
        if not {"items", *NUTRITION_FIELDS} <= row["target"].keys():
            raise ValueError(f"Row {index} in {split}.jsonl has an incomplete target")
    return rows


def build_ingredient_vocab(train_records: list[dict]) -> dict[str, int]:
    other_splits = sorted({row.get("split") for row in train_records if row.get("split") not in (None, "train")})
    if other_splits:
        raise ValueError(f"Ingredient vocabulary must be built from train records only; got {other_splits}")
    names = sorted({item["name"] for row in train_records for item in row["target"]["items"]})
    return {name: index for index, name in enumerate(names)}


class Nutrition5kDataset(Dataset):
    def __init__(self, records, image_root, ingredient_vocab: dict[str, int], transform=None):
        self.records = records
        self.image_root = Path(image_root)
        self.ingredient_vocab = ingredient_vocab
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image_path = self.image_root.joinpath(*row["image"].replace("\\", "/").split("/"))
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        target = row["target"]
        multi_hot = torch.zeros(len(self.ingredient_vocab), dtype=torch.float32)
        item_weights = torch.zeros_like(multi_hot)
        unknown_names = []
        for item in target["items"]:
            class_id = self.ingredient_vocab.get(item["name"])
            if class_id is not None:
                multi_hot[class_id] = 1.0
                item_weights[class_id] += float(item["weight_g"])
            else:
                unknown_names.append(item["name"])
        dish_values = torch.tensor([float(target[name]) for name in NUTRITION_FIELDS], dtype=torch.float32)
        return {"image": image, "ingredient_targets": multi_hot, "item_weights_g": item_weights,
                "dish_targets": dish_values, "dish_id": row["dish_id"],
                "unknown_ingredient_names": tuple(unknown_names)}


def collate_nutrition(batch):
    """Collate image tensors and keep string metadata as Python lists."""
    return {
        "image": torch.stack([row["image"] for row in batch]),
        "ingredient_targets": torch.stack([row["ingredient_targets"] for row in batch]),
        "item_weights_g": torch.stack([row["item_weights_g"] for row in batch]),
        "dish_targets": torch.stack([row["dish_targets"] for row in batch]),
        "dish_id": [row["dish_id"] for row in batch],
        "unknown_ingredient_names": [row["unknown_ingredient_names"] for row in batch],
    }
