"""Small real-data forward/backward check for B4 mass-aware positive BCE."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import (Nutrition5kDataset, build_ingredient_vocab,
                                           collate_nutrition, load_split)
from foodlens.datasets.transforms import build_transforms
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.training.nutrition_objectives import (B4TargetStats, b4_multitask_loss,
                                                    build_b4_class_pos_weight,
                                                    build_b4_positive_mass_weight)
from foodlens.training.train_a1 import load_config, pick_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/b4_nutrition5k_mass_aware.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    paths, data_cfg, model_cfg, train_cfg = (config[name] for name in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")[:2]
    all_train_records = load_split(paths["annotations_dir"], "train")
    ingredient_vocab = build_ingredient_vocab(all_train_records)
    stats = B4TargetStats.load(paths["target_stats"])
    class_pos_weight = build_b4_class_pos_weight(
        all_train_records, ingredient_vocab,
        exponent=float(train_cfg["class_pos_weight_exponent"]),
        maximum=float(train_cfg["class_pos_weight_max"]),
        smoothing=float(train_cfg["class_pos_weight_smoothing"]),
        normalize_mean=bool(train_cfg["class_pos_weight_normalize_mean"]))
    settings = train_cfg["positive_mass_weight"]
    mass_weight = build_b4_positive_mass_weight(
        all_train_records, ingredient_vocab, exponent=float(settings["exponent"]),
        minimum=float(settings["minimum"]), maximum=float(settings["maximum"]))
    _, eval_transform = build_transforms(int(data_cfg["image_size"]))
    dataset = Nutrition5kDataset(train_records, paths["image_root"], ingredient_vocab, eval_transform)
    loader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate_nutrition)
    batch = next(iter(loader))
    device = pick_device(config["device"])
    model = B4NutritionNet(len(ingredient_vocab), backbone_name=str(model_cfg["backbone_name"]),
                           dropout=float(model_cfg["dropout"]), pretrained=False,
                           unfreeze_layers=model_cfg.get("unfreeze_layers", ())).to(device)
    outputs = model(batch["image"].to(device))
    losses = b4_multitask_loss(outputs, batch, stats,
                               lambda_cls=float(train_cfg["lambda_cls"]),
                               lambda_item=float(train_cfg["lambda_item"]),
                               lambda_dish=float(train_cfg["lambda_dish"]),
                               class_pos_weight=class_pos_weight,
                               positive_mass_weight=mass_weight)
    if not all(torch.isfinite(value).item() for value in losses.values()):
        raise RuntimeError("Mass-aware B4 loss produced a non-finite value")
    losses["total"].backward()
    grad = model.ingredient_head[-1].weight.grad
    if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
        raise RuntimeError("Mass-aware B4 loss did not produce finite nonzero classification gradients")
    print(json.dumps({"samples": len(train_records), "device": str(device),
                      "train_positive_pairs": mass_weight["train_positive_pairs"],
                      "reference_mass_g": mass_weight["reference_mass_g"],
                      "positive_weight_normalization": mass_weight["normalization"],
                      "losses": {key: float(value.detach()) for key, value in losses.items()},
                      "classification_gradient_norm": float(grad.norm())}, indent=2))


if __name__ == "__main__":
    main()
