"""JSON-schema tokenization and image dataset for the B1 structured generator."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS


SPECIAL_TOKENS = ("<PAD>", "<BOS>", "<EOS>", "<UNK>", "<NAME_START>", "<NAME_END>")
JSON_TOKENS = (
    "<LBRACE>", "<RBRACE>", "<LBRACKET>", "<RBRACKET>", "<COLON>", "<COMMA>",
    "<KEY_ITEMS>", "<KEY_NAME>", "<KEY_WEIGHT>", "<KEY_TOTAL_WEIGHT>",
    "<KEY_TOTAL_CALORIES>", "<KEY_PROTEIN>", "<KEY_FAT>", "<KEY_CARBOHYDRATE>",
)
KEY_TOKEN = {
    "items": "<KEY_ITEMS>", "name": "<KEY_NAME>", "weight_g": "<KEY_WEIGHT>",
    "total_weight_g": "<KEY_TOTAL_WEIGHT>", "total_calories_kcal": "<KEY_TOTAL_CALORIES>",
    "protein_g": "<KEY_PROTEIN>", "fat_g": "<KEY_FAT>", "carbohydrate_g": "<KEY_CARBOHYDRATE>",
}
RENDER_TOKEN = {
    "<LBRACE>": "{", "<RBRACE>": "}", "<LBRACKET>": "[", "<RBRACKET>": "]",
    "<COLON>": ":", "<COMMA>": ",", "<KEY_ITEMS>": '"items"', "<KEY_NAME>": '"name"',
    "<KEY_WEIGHT>": '"weight_g"', "<KEY_TOTAL_WEIGHT>": '"total_weight_g"',
    "<KEY_TOTAL_CALORIES>": '"total_calories_kcal"', "<KEY_PROTEIN>": '"protein_g"',
    "<KEY_FAT>": '"fat_g"', "<KEY_CARBOHYDRATE>": '"carbohydrate_g"',
}
BYTE_TOKENS = tuple(f"<BYTE_{value:02X}>" for value in range(256))


class NutritionJsonTokenizer:
    """Compact typed JSON tokens with train-only ingredient tokens and byte fallback."""

    version = 1

    def __init__(self, ingredient_names):
        self.ingredient_names = tuple(sorted(set(ingredient_names)))
        ingredient_tokens = tuple(f"<ING_{index:04d}>" for index in range(len(self.ingredient_names)))
        self.tokens = (*SPECIAL_TOKENS, *JSON_TOKENS, *BYTE_TOKENS, *ingredient_tokens)
        self.stoi = {token: index for index, token in enumerate(self.tokens)}
        self.ingredient_to_token = {
            name: self.stoi[ingredient_tokens[index]] for index, name in enumerate(self.ingredient_names)
        }
        self.token_to_ingredient = {
            self.stoi[ingredient_tokens[index]]: name for index, name in enumerate(self.ingredient_names)
        }

    @classmethod
    def from_train_records(cls, train_records):
        other_splits = sorted({row.get("split") for row in train_records
                               if row.get("split") not in (None, "train")})
        if other_splits:
            raise ValueError(f"JSON tokenizer must be built from train records only; got {other_splits}")
        names = {item["name"] for row in train_records for item in row["target"]["items"]}
        return cls(names)

    @property
    def pad_id(self):
        return self.stoi["<PAD>"]

    @property
    def bos_id(self):
        return self.stoi["<BOS>"]

    @property
    def eos_id(self):
        return self.stoi["<EOS>"]

    def _byte_ids(self, text: str):
        return [self.stoi[BYTE_TOKENS[value]] for value in text.encode("utf-8")]

    def _name_ids(self, name: str):
        known = self.ingredient_to_token.get(name)
        if known is not None:
            return [known]
        return [self.stoi["<NAME_START>"], *self._byte_ids(name), self.stoi["<NAME_END>"]]

    @staticmethod
    def _number_text(value) -> str:
        return f"{float(value):.1f}"

    def encode_target(self, target: dict) -> list[int]:
        ids = [self.bos_id, self.stoi["<LBRACE>"], self.stoi[KEY_TOKEN["items"]],
               self.stoi["<COLON>"], self.stoi["<LBRACKET>"]]
        for index, item in enumerate(target["items"]):
            if index:
                ids.append(self.stoi["<COMMA>"])
            ids.extend((self.stoi["<LBRACE>"], self.stoi[KEY_TOKEN["name"]], self.stoi["<COLON>"]))
            ids.extend(self._name_ids(item["name"]))
            ids.extend((self.stoi["<COMMA>"], self.stoi[KEY_TOKEN["weight_g"]], self.stoi["<COLON>"]))
            ids.extend(self._byte_ids(self._number_text(item["weight_g"])))
            ids.append(self.stoi["<RBRACE>"])
        ids.extend((self.stoi["<RBRACKET>"], self.stoi["<COMMA>"],
                     self.stoi[KEY_TOKEN["total_weight_g"]], self.stoi["<COLON>"]))
        ids.extend(self._byte_ids(self._number_text(target["total_weight_g"])))
        for field in NUTRITION_FIELDS[1:]:
            ids.append(self.stoi["<COMMA>"])
            ids.append(self.stoi[KEY_TOKEN[field]])
            ids.append(self.stoi["<COLON>"])
            ids.extend(self._byte_ids(self._number_text(target[field])))
        ids.extend((self.stoi["<RBRACE>"], self.eos_id))
        return ids

    def decode(self, token_ids) -> str:
        output = []
        name_bytes = None
        for raw_id in token_ids:
            token_id = int(raw_id)
            if token_id == self.eos_id:
                break
            if token_id in {self.pad_id, self.bos_id}:
                continue
            if token_id in self.token_to_ingredient:
                output.append(json.dumps(self.token_to_ingredient[token_id], ensure_ascii=False))
                continue
            token = self.tokens[token_id] if 0 <= token_id < len(self.tokens) else "<UNK>"
            if token == "<NAME_START>":
                name_bytes = bytearray()
            elif token == "<NAME_END>":
                decoded = bytes(name_bytes or b"").decode("utf-8", errors="replace")
                output.append(json.dumps(decoded, ensure_ascii=False))
                name_bytes = None
            elif token.startswith("<BYTE_"):
                value = int(token[6:8], 16)
                if name_bytes is not None:
                    name_bytes.append(value)
                else:
                    output.append(chr(value))
            elif token in RENDER_TOKEN:
                output.append(RENDER_TOKEN[token])
        rendered = "".join(output)
        return rendered

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": self.version, "ingredient_names": self.ingredient_names},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != cls.version:
            raise ValueError(f"Unsupported Nutrition JSON tokenizer version: {payload.get('version')}")
        return cls(payload["ingredient_names"])


class NutritionJsonDataset(Dataset):
    def __init__(self, records, image_root, tokenizer: NutritionJsonTokenizer, transform=None):
        self.records = records
        self.image_root = Path(image_root)
        self.tokenizer = tokenizer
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
        return {"image": image, "token_ids": torch.tensor(self.tokenizer.encode_target(row["target"]),
                                                           dtype=torch.long),
                "dish_id": row["dish_id"], "image_path": row["image"]}


def collate_nutrition_json(batch, pad_id: int, max_length: int | None = None):
    lengths = [len(row["token_ids"]) for row in batch]
    if max_length is not None and max(lengths) > max_length:
        raise ValueError(f"A target sequence has {max(lengths)} tokens, exceeding max_length={max_length}")
    width = max(lengths)
    sequences = torch.full((len(batch), width), pad_id, dtype=torch.long)
    for index, row in enumerate(batch):
        sequences[index, :lengths[index]] = row["token_ids"]
    return {"image": torch.stack([row["image"] for row in batch]),
            "decoder_input_ids": sequences[:, :-1], "target_ids": sequences[:, 1:],
            "lengths": torch.tensor(lengths, dtype=torch.long),
            "dish_id": [row["dish_id"] for row in batch],
            "image_path": [row["image_path"] for row in batch]}
