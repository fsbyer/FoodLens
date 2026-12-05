"""Food-500 Cap reader and fixed image-level train/validation split."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from foodlens.tokenizer import Vocabulary


def load_records(path: str | Path) -> list[dict]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(not {"cat", "filename", "caption"} <= row.keys() for row in records):
        raise ValueError(f"Unexpected Food-500 Cap annotation schema: {path}")
    return records


def make_fixed_split(records: list[dict], val_fraction: float, seed: int, excluded_filenames=()):
    """Split official train by image; optionally quarantine explicit train/test collisions."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    by_image: dict[str, list[dict]] = defaultdict(list)
    excluded = {Path(name.replace("\\", "/")).as_posix() for name in excluded_filenames}
    quarantined = [row for row in records
                   if Path(row["filename"].replace("\\", "/")).as_posix() in excluded]
    for row in records:
        if Path(row["filename"].replace("\\", "/")).as_posix() in excluded:
            continue
        by_image[Path(row["filename"].replace("\\", "/")).as_posix()].append(row)
    filenames = sorted(by_image)
    random.Random(seed).shuffle(filenames)
    val_count = max(1, round(len(filenames) * val_fraction))
    val_names = set(filenames[:val_count])
    train = [row for name in filenames[val_count:] for row in by_image[name]]
    val = [row for name in filenames[:val_count] for row in by_image[name]]
    return train, val, sorted(filenames[val_count:]), sorted(val_names), quarantined


def image_path(image_root: str | Path, filename: str) -> Path:
    return Path(image_root).joinpath(*filename.replace("\\", "/").split("/"))


class CaptionTrainDataset(Dataset):
    """One row per image-caption pair; references remain grouped for validation."""
    def __init__(self, records, image_root, vocab: Vocabulary, transform=None, max_length=40):
        self.records = records
        self.image_root = Path(image_root)
        self.vocab = vocab
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        path = image_path(self.image_root, row["filename"])
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        ids = self.vocab.encode(row["caption"], self.max_length)
        return image, torch.tensor(ids, dtype=torch.long), row["filename"]


class CaptionEvalDataset(Dataset):
    def __init__(self, records, image_root, transform=None):
        self.image_root, self.transform = Path(image_root), transform
        grouped = defaultdict(list)
        for row in records:
            grouped[row["filename"]].append(row["caption"])
        self.items = sorted(grouped.items())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        filename, captions = self.items[index]
        with Image.open(image_path(self.image_root, filename)) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, captions, filename


def collate_train(batch, pad_id=0):
    images, sequences, filenames = zip(*batch)
    max_len = max(len(sequence) for sequence in sequences)
    tokens = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for index, sequence in enumerate(sequences):
        tokens[index, :len(sequence)] = sequence
    return torch.stack(images), tokens, list(filenames)


def collate_eval(batch):
    images, captions, filenames = zip(*batch)
    return torch.stack(images), list(captions), list(filenames)
