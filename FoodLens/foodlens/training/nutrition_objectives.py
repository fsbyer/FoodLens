"""Train-only numeric scaling, B4 multi-task losses and structured decoding."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS


def _check_train_only(records):
    other_splits = sorted({row.get("split") for row in records if row.get("split") not in (None, "train")})
    if other_splits:
        raise ValueError(f"Statistics must be built from train records only; got splits={other_splits}")


def _mean_std(values):
    if not values:
        return 0.0, 1.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, max(math.sqrt(variance), 1e-3)


@dataclass(frozen=True)
class B4TargetStats:
    ingredient_names: tuple[str, ...]
    item_log_mean: tuple[float, ...]
    item_log_std: tuple[float, ...]
    dish_log_mean: tuple[float, ...]
    dish_log_std: tuple[float, ...]
    item_scale_mode: str = "class"

    def to_dict(self):
        return {"version": 1, "ingredient_names": list(self.ingredient_names),
                "item_log_mean": list(self.item_log_mean), "item_log_std": list(self.item_log_std),
                "dish_fields": list(NUTRITION_FIELDS), "dish_log_mean": list(self.dish_log_mean),
                "dish_log_std": list(self.dish_log_std), "item_scale_mode": self.item_scale_mode}

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload):
        if payload.get("version") != 1 or tuple(payload.get("dish_fields", ())) != NUTRITION_FIELDS:
            raise ValueError("Unsupported B4 target-statistics schema")
        return cls(tuple(payload["ingredient_names"]), tuple(payload["item_log_mean"]),
                   tuple(payload["item_log_std"]), tuple(payload["dish_log_mean"]),
                   tuple(payload["dish_log_std"]), str(payload.get("item_scale_mode", "class")))

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_b4_target_stats(train_records, ingredient_vocab: dict[str, int], *,
                          item_scale_mode: str = "class") -> B4TargetStats:
    """Compute train-only log-mass and log-nutrition statistics.

    `class` uses a separate mean/std per ingredient (the original B4 protocol). `global`
    uses one shared mass mean/std across observed train ingredient portions, repeated for
    all classes to stabilize the long tail.
    """
    _check_train_only(train_records)
    if item_scale_mode not in {"class", "global"}:
        raise ValueError("item_scale_mode must be 'class' or 'global'")
    names = tuple(name for name, _ in sorted(ingredient_vocab.items(), key=lambda pair: pair[1]))
    item_values: list[list[float]] = [[] for _ in names]
    dish_values: list[list[float]] = [[] for _ in NUTRITION_FIELDS]
    for row in train_records:
        row_weights = {}
        for item in row["target"]["items"]:
            class_id = ingredient_vocab.get(item["name"])
            if class_id is not None:
                row_weights[class_id] = row_weights.get(class_id, 0.0) + max(0.0, float(item["weight_g"]))
        for class_id, mass in row_weights.items():
            item_values[class_id].append(math.log1p(mass))
        for field_id, field in enumerate(NUTRITION_FIELDS):
            dish_values[field_id].append(math.log1p(max(0.0, float(row["target"][field]))))
    if item_scale_mode == "global":
        global_item_stats = _mean_std([value for values in item_values for value in values])
        item_stats = [global_item_stats] * len(names)
    else:
        item_stats = [_mean_std(values) for values in item_values]
    dish_stats = [_mean_std(values) for values in dish_values]
    return B4TargetStats(names, tuple(mean for mean, _ in item_stats), tuple(std for _, std in item_stats),
                         tuple(mean for mean, _ in dish_stats), tuple(std for _, std in dish_stats),
                         item_scale_mode)


def build_b4_class_pos_weight(train_records, ingredient_vocab: dict[str, int], *,
                              exponent: float = 0.5, maximum: float = 5.0,
                              smoothing: float = 1.0, normalize_mean: bool = True):
    """Build stable inverse-prevalence BCE positive weights from train images only.

    The square-root ratio and cap reduce rare-class amplification; normalizing the mean
    keeps the positive-term scale near the ordinary BCE scale.
    """
    _check_train_only(train_records)
    if exponent < 0 or maximum < 1 or smoothing <= 0:
        raise ValueError("Invalid class positive-weight settings")
    names = tuple(name for name, _ in sorted(ingredient_vocab.items(), key=lambda pair: pair[1]))
    counts = Counter()
    for row in train_records:
        counts.update({item["name"] for item in row["target"]["items"]})
    samples = max(1, len(train_records))
    positive = torch.tensor([counts.get(name, 0) for name in names], dtype=torch.float64)
    negative = (samples - positive).clamp_min(0)
    weights = ((negative + smoothing) / (positive + smoothing)).pow(exponent)
    weights = weights.clamp(min=1.0, max=float(maximum))
    if normalize_mean:
        weights = weights / weights.mean().clamp_min(1e-12)
    return weights.float()


def build_b4_positive_mass_weight(train_records, ingredient_vocab: dict[str, int], *,
                                  exponent: float = 0.5, minimum: float = 0.5,
                                  maximum: float = 2.0):
    """Create clipped, mean-normalized positive BCE mass weights from train portions only.

    Each dish/ingredient pair is counted once after duplicate ingredient masses are summed,
    matching the B4 multi-hot and item-mass targets. A square-root transform makes the
    weight change gradual; a train median provides a robust reference scale.
    """
    _check_train_only(train_records)
    if exponent < 0 or minimum <= 0 or maximum < minimum:
        raise ValueError("Invalid positive mass-weight settings")
    masses = []
    for row in train_records:
        row_weights = Counter()
        for item in row["target"]["items"]:
            if item["name"] in ingredient_vocab:
                row_weights[item["name"]] += max(0.0, float(item["weight_g"]))
        masses.extend(float(value) for value in row_weights.values() if value > 0)
    if not masses:
        raise ValueError("No positive train ingredient masses available for mass-aware BCE")
    reference_mass_g = float(median(masses))
    clipped = [min(max((mass / reference_mass_g) ** exponent, minimum), maximum) for mass in masses]
    normalization = sum(clipped) / len(clipped)
    return {
        "source_split": "train",
        "reference_mass_g": reference_mass_g,
        "exponent": float(exponent),
        "minimum": float(minimum),
        "maximum": float(maximum),
        "normalization": float(normalization),
        "train_positive_pairs": len(masses),
        "raw_clipped_mean": float(normalization),
        "normalized_train_mean": 1.0,
        "formula": "clamp((item_weight_g/reference_mass_g)^exponent, minimum, maximum)/normalization",
    }


def build_b4_joint_mass_stats(train_records, ingredient_vocab: dict[str, int], *,
                              max_mass_multiplier: float = 2.0):
    """Robust scales and prediction cap derived only from positive train portions."""
    _check_train_only(train_records)
    if max_mass_multiplier < 1:
        raise ValueError("max_mass_multiplier must be at least one")
    masses = []
    for row in train_records:
        row_masses = Counter()
        for item in row["target"]["items"]:
            if item["name"] in ingredient_vocab:
                row_masses[item["name"]] += max(0.0, float(item["weight_g"]))
        masses.extend(value for value in row_masses.values() if value > 0)
    if not masses:
        raise ValueError("No positive train ingredient masses available for joint supervision")
    ordered = sorted(masses)
    # A high train percentile limits expm1 overflow and pathological early predictions.
    p995 = ordered[min(len(ordered) - 1, math.ceil(0.995 * len(ordered)) - 1)]
    return {
        "source_split": "train",
        "positive_mass_median_g": float(median(ordered)),
        "positive_mass_p995_g": float(p995),
        "prediction_cap_g": float(p995 * max_mass_multiplier),
        "max_mass_multiplier": float(max_mass_multiplier),
        "positive_pairs": len(ordered),
        "loss_normalization": "separate positive/negative means, then equal average",
    }


def b4_joint_expected_mass_loss(outputs, batch, stats: B4TargetStats, joint_stats: dict, *, delta: float = 1.0):
    """Expected-mass SmoothL1 loss; all inverse-log calculations stay in FP32."""
    device = outputs["ingredient_logits"].device
    if joint_stats.get("source_split") != "train":
        raise ValueError("Joint mass scales must be derived from train data only")
    mass_scale = float(joint_stats["positive_mass_median_g"])
    cap_g = float(joint_stats["prediction_cap_g"])
    if mass_scale <= 0 or cap_g <= 0 or delta <= 0:
        raise ValueError("Invalid joint mass scale, cap or Huber delta")
    # Autocast can make expm1 inaccurate/overflow on long-tailed raw grams. Convert
    # model outputs and all inverse transforms to FP32 before applying expm1.
    with torch.autocast(device_type=device.type, enabled=False):
        normalized = outputs["item_mass_normalized"].float()
        means = torch.as_tensor(stats.item_log_mean, device=device, dtype=torch.float32)
        stds = torch.as_tensor(stats.item_log_std, device=device, dtype=torch.float32)
        log_mass = (normalized * stds + means).clamp(min=0.0, max=math.log1p(cap_g))
        conditional_mass = torch.expm1(log_mass).clamp(min=0.0, max=cap_g)
        probabilities = torch.sigmoid(outputs["ingredient_logits"].float())
        soft_mass = probabilities * conditional_mass
        target_mass = batch["item_weights_g"].to(device=device, dtype=torch.float32).clamp_min(0.0)
        presence = batch["ingredient_targets"].to(device=device, dtype=torch.float32) > 0
        positive = presence
        negative = ~presence
        scaled_error = (soft_mass - target_mass) / mass_scale
        per_class = F.smooth_l1_loss(scaled_error, torch.zeros_like(scaled_error),
                                     beta=delta, reduction="none")
        positive_loss = (per_class * positive).sum() / positive.sum().clamp_min(1)
        negative_loss = (per_class * negative).sum() / negative.sum().clamp_min(1)
        loss = 0.5 * (positive_loss + negative_loss)
        if not torch.isfinite(loss) or not torch.isfinite(soft_mass).all():
            raise FloatingPointError("Non-finite B4 joint expected-mass loss or prediction")
    return {"joint_mass": loss, "joint_mass_positive": positive_loss,
            "joint_mass_negative": negative_loss, "soft_mass_g": soft_mass}


def b4_multitask_loss(outputs, batch, stats: B4TargetStats, *, lambda_cls: float = 1.0,
                      lambda_item: float = 1.0, lambda_dish: float = 1.0, huber_delta: float = 1.0,
                      class_pos_weight: torch.Tensor | None = None,
                      positive_mass_weight: dict | None = None,
                      lambda_joint_mass: float = 0.0, joint_mass_stats: dict | None = None,
                      joint_mass_delta: float = 1.0):
    device = outputs["ingredient_logits"].device
    item_mean = torch.as_tensor(stats.item_log_mean, device=device, dtype=torch.float32)
    item_std = torch.as_tensor(stats.item_log_std, device=device, dtype=torch.float32)
    dish_mean = torch.as_tensor(stats.dish_log_mean, device=device, dtype=torch.float32)
    dish_std = torch.as_tensor(stats.dish_log_std, device=device, dtype=torch.float32)
    presence = batch["ingredient_targets"].to(device).float()
    item_grams = batch["item_weights_g"].to(device).float().clamp_min(0)
    item_target = (torch.log1p(item_grams) - item_mean) / item_std
    item_error = F.huber_loss(outputs["item_mass_normalized"].float(), item_target,
                              delta=huber_delta, reduction="none")
    item_loss = (item_error * presence).sum() / presence.sum().clamp_min(1.0)
    dish_values = batch["dish_targets"].to(device).float().clamp_min(0)
    dish_target = (torch.log1p(dish_values) - dish_mean) / dish_std
    dish_loss = F.huber_loss(outputs["dish_nutrition_normalized"].float(), dish_target,
                             delta=huber_delta, reduction="mean")
    positive_weight = None if class_pos_weight is None else class_pos_weight.to(device=device, dtype=torch.float32)
    if positive_weight is not None and positive_weight.shape != (presence.shape[1],):
        raise ValueError(f"Expected {presence.shape[1]} class positive weights, got {tuple(positive_weight.shape)}")
    logits = outputs["ingredient_logits"].float()
    if positive_mass_weight is None:
        cls_loss = F.binary_cross_entropy_with_logits(logits, presence, pos_weight=positive_weight)
    else:
        if positive_mass_weight.get("source_split") != "train":
            raise ValueError("Positive mass weights must be derived from the train split")
        reference_mass = float(positive_mass_weight["reference_mass_g"])
        normalization = float(positive_mass_weight["normalization"])
        exponent = float(positive_mass_weight["exponent"])
        minimum = float(positive_mass_weight["minimum"])
        maximum = float(positive_mass_weight["maximum"])
        if reference_mass <= 0 or normalization <= 0:
            raise ValueError("Invalid positive mass-weight scale or normalization")
        factors = (item_grams.clamp_min(1e-8) / reference_mass).pow(exponent).clamp(minimum, maximum)
        factors = torch.where(presence > 0, factors / normalization, torch.ones_like(factors))
        elementwise = F.binary_cross_entropy_with_logits(logits, presence, pos_weight=positive_weight,
                                                         reduction="none")
        cls_loss = (elementwise * factors).mean()
    losses = {"total": lambda_cls * cls_loss + lambda_item * item_loss + lambda_dish * dish_loss,
              "ingredient": cls_loss, "item_mass": item_loss, "dish": dish_loss}
    if lambda_joint_mass:
        if joint_mass_stats is None:
            raise ValueError("joint_mass_stats are required when lambda_joint_mass is nonzero")
        joint = b4_joint_expected_mass_loss(outputs, batch, stats, joint_mass_stats, delta=joint_mass_delta)
        losses["joint_mass"] = joint["joint_mass"]
        losses["joint_mass_positive"] = joint["joint_mass_positive"]
        losses["joint_mass_negative"] = joint["joint_mass_negative"]
        losses["total"] = losses["total"] + lambda_joint_mass * joint["joint_mass"]
    return losses


def _inverse_log(value: float, mean: float, std: float) -> float:
    log_value = max(-20.0, min(40.0, value * std + mean))
    return max(0.0, math.expm1(log_value))


def b4_prediction_to_json(outputs, stats: B4TargetStats, *, threshold: float = 0.5):
    """Convert one model output to the teacher JSON schema using nonnegative values."""
    logits = outputs["ingredient_logits"].detach().float().cpu().reshape(-1)
    item_values = outputs["item_mass_normalized"].detach().float().cpu().reshape(-1)
    dish_values = outputs["dish_nutrition_normalized"].detach().float().cpu().reshape(-1)
    probabilities = torch.sigmoid(logits)
    items = []
    for index, name in enumerate(stats.ingredient_names):
        if float(probabilities[index]) >= threshold:
            weight = _inverse_log(float(item_values[index]), stats.item_log_mean[index], stats.item_log_std[index])
            items.append({"name": name, "weight_g": round(weight, 1)})
    dish = [_inverse_log(float(dish_values[index]), stats.dish_log_mean[index], stats.dish_log_std[index])
            for index in range(len(NUTRITION_FIELDS))]
    return {"items": items, **{name: round(value, 1) for name, value in zip(NUTRITION_FIELDS, dish)}}
