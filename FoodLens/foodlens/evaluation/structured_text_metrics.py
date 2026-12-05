"""COCO-caption text metrics for canonicalized structured JSON generations."""
from __future__ import annotations

import json
import math

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS
from foodlens.evaluation.caption_metrics import compute_caption_metrics


def _canonical_json(value, fallback=""):
    if not isinstance(value, dict) or not isinstance(value.get("items"), list):
        return fallback or ""
    masses = {}
    for item in value["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return fallback or ""
        try:
            mass = float(item.get("weight_g", 0.0))
        except (TypeError, ValueError):
            return fallback or ""
        if not math.isfinite(mass):
            return fallback or ""
        name = item["name"]
        masses[name] = masses.get(name, 0.0) + mass
    items = [{"name": name, "weight_g": round(mass, 1)} for name, mass in sorted(masses.items())]
    result = {"items": items}
    for field in NUTRITION_FIELDS:
        try:
            number = float(value.get(field, 0.0))
        except (TypeError, ValueError):
            number = 0.0
        if not math.isfinite(number):
            number = 0.0
        result[field] = round(number, 1)
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def compute_structured_text_metrics(predictions, target_rows, raw_texts=None):
    """Compute task-one text metrics on order-invariant canonical JSON strings.

    Ingredient items are sorted by exact name and duplicate names are aggregated before
    serialization, since JSON object/list ordering is not a semantic target. Invalid or
    structurally unusable generations retain their raw text when available.
    """
    if len(predictions) != len(target_rows):
        raise ValueError("Prediction and target counts must match")
    if raw_texts is not None and len(raw_texts) != len(predictions):
        raise ValueError("Raw text and prediction counts must match")
    references, hypotheses = {}, {}
    for index, (prediction, row) in enumerate(zip(predictions, target_rows)):
        key = str(row["dish_id"])
        if key in references:
            raise ValueError(f"Duplicate dish_id in structured text evaluation: {key}")
        references[key] = [_canonical_json(row["target"])]
        raw = raw_texts[index] if raw_texts is not None else ""
        hypotheses[key] = _canonical_json(prediction, fallback=raw)
    return compute_caption_metrics(references, hypotheses)
