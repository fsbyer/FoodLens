"""Training tokenizer. Evaluation uses COCO-caption's PTB tokenizer instead."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|\d+(?:\.\d+)?|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text.strip())]


class Vocabulary:
    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"

    def __init__(self, tokens: list[str]):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_frequency: int = 1) -> "Vocabulary":
        counts = Counter(token for text in texts for token in tokenize(text))
        specials = [cls.PAD, cls.BOS, cls.EOS, cls.UNK]
        tokens = specials + sorted(token for token, count in counts.items()
                                   if count >= min_frequency and token not in specials)
        return cls(tokens)

    def encode(self, text: str, max_length: int | None = None) -> list[int]:
        ids = [self.stoi[self.BOS]]
        ids.extend(self.stoi.get(token, self.stoi[self.UNK]) for token in tokenize(text))
        ids.append(self.stoi[self.EOS])
        return ids[:max_length] if max_length else ids

    def decode(self, ids) -> str:
        words = []
        for value in ids:
            token = self.itos[int(value)]
            if token == self.EOS:
                break
            if token not in (self.PAD, self.BOS):
                words.append(token)
        text = " ".join(words)
        return re.sub(r"\s+([,.;:!?])", r"\1", text)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"tokens": self.itos}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["tokens"])

    @property
    def pad_id(self) -> int:
        return self.stoi[self.PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.EOS]

