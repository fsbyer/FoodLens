"""Validation metrics for Nutrition5k structured predictions; failures remain in totals."""
from __future__ import annotations

import math
import json

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS


def strict_json_loads(text):
    """Parse RFC-compatible JSON; Python's permissive NaN/Infinity extensions are rejected."""
    def reject_constant(value):
        raise ValueError(f"Non-standard JSON numeric constant: {value}")
    return json.loads(text, parse_constant=reject_constant)


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _error_summary(errors):
    if not errors:
        return {"median": None, "p90": None, "p99": None, "max": None}
    return {"median": _percentile(errors, 0.5), "p90": _percentile(errors, 0.9),
            "p99": _percentile(errors, 0.99), "max": max(errors)}


def _finite_nonnegative(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value >= 0


def _schema_compliant(prediction):
    required = {"items", *NUTRITION_FIELDS}
    if not isinstance(prediction, dict) or not required <= prediction.keys():
        return False
    if not isinstance(prediction["items"], list):
        return False
    for item in prediction["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            return False
        if not _finite_nonnegative(item.get("weight_g")):
            return False
    return all(_finite_nonnegative(prediction.get(field)) for field in NUTRITION_FIELDS)


def evaluate_nutrition_predictions(predictions, targets):
    """Measure schema rate, exact-name ingredient F1 and physical-unit MAE.

    `None` predictions represent invalid JSON. They count as empty ingredient predictions and
    zero-valued numeric predictions, so malformed outputs are not dropped from the errors.
    """
    if len(predictions) != len(targets):
        raise ValueError("Prediction and target counts must match")
    valid_json = [prediction is not None for prediction in predictions]
    compliant = [_schema_compliant(prediction) for prediction in predictions]
    true_positive = false_positive = false_negative = 0
    mass_errors = []
    dish_errors = {field: [] for field in NUTRITION_FIELDS}
    for prediction, row in zip(predictions, targets):
        prediction = prediction if isinstance(prediction, dict) else {}
        raw_items = prediction.get("items", [])
        predicted_weights = {}
        if isinstance(raw_items, list):
            for item in raw_items:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    try:
                        value = float(item.get("weight_g", 0.0))
                    except (TypeError, ValueError):
                        value = 0.0
                    if not math.isfinite(value):
                        value = 0.0
                    predicted_weights[item["name"]] = predicted_weights.get(item["name"], 0.0) + value
        target_weights = {}
        for item in row["target"]["items"]:
            target_weights[item["name"]] = target_weights.get(item["name"], 0.0) + float(item["weight_g"])
        predicted_names, target_names = set(predicted_weights), set(target_weights)
        true_positive += len(predicted_names & target_names)
        false_positive += len(predicted_names - target_names)
        false_negative += len(target_names - predicted_names)
        for name in predicted_names | target_names:
            mass_errors.append(abs(predicted_weights.get(name, 0.0) - target_weights.get(name, 0.0)))
        for field in NUTRITION_FIELDS:
            try:
                estimate = float(prediction.get(field, 0.0))
            except (TypeError, ValueError):
                estimate = 0.0
            if not math.isfinite(estimate):
                estimate = 0.0
            dish_errors[field].append(abs(estimate - float(row["target"][field])))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    dish_mae = {field: sum(values) / max(1, len(values)) for field, values in dish_errors.items()}
    dish_mse = {field: sum(value * value for value in values) / max(1, len(values))
                for field, values in dish_errors.items()}
    return {
        "json_valid_rate": sum(valid_json) / max(1, len(valid_json)),
        "schema_compliance_rate": sum(compliant) / max(1, len(compliant)),
        "ingredient_precision": precision,
        "ingredient_recall": recall,
        "ingredient_f1": f1,
        "item_weight_mae_g": sum(mass_errors) / max(1, len(mass_errors)),
        "item_weight_mse_g2": sum(value * value for value in mass_errors) / max(1, len(mass_errors)),
        "item_weight_pairs": len(mass_errors),
        "item_weight_absolute_error_quantiles_g": _error_summary(mass_errors),
        "dish_mae": dish_mae,
        "dish_mse": dish_mse,
        "dish_absolute_error_quantiles": {field: _error_summary(values)
                                          for field, values in dish_errors.items()},
        "samples": len(targets),
    }
