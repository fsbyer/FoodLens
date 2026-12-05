"""Measure per-task gradients into B4's shared last ViT block on a fixed train batch."""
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
from foodlens.training.nutrition_objectives import B4TargetStats, b4_multitask_loss


def _vector_norm_and_flat(grads):
    pieces = [grad.detach().float().reshape(-1) for grad in grads if grad is not None]
    if not pieces:
        return 0.0, torch.empty(0)
    vector = torch.cat(pieces)
    return float(vector.norm()), vector


def run(checkpoint_path: Path, output_path: Path, batch_size: int):
    checkpoint_path = checkpoint_path.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")
    vocab = build_ingredient_vocab(train_records)
    stats = B4TargetStats.from_dict(checkpoint["target_stats"])
    _, transform = build_transforms(int(data_cfg["image_size"]))
    dataset = Nutrition5kDataset(train_records[:batch_size], paths["image_root"], vocab, transform)
    batch = next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                                 collate_fn=collate_nutrition)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = B4NutritionNet(len(vocab), backbone_name=str(model_cfg["backbone_name"]),
                           dropout=float(model_cfg["dropout"]), pretrained=False,
                           unfreeze_layers=model_cfg.get("unfreeze_layers", ())).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    images = batch["image"].to(device)
    outputs = model(images)
    values = train_cfg.get("class_pos_weight_values")
    pos_weight = torch.tensor(values, dtype=torch.float32, device=device) if values else None
    losses = b4_multitask_loss(outputs, batch, stats,
                              lambda_cls=float(train_cfg["lambda_cls"]),
                              lambda_item=float(train_cfg["lambda_item"]),
                              lambda_dish=float(train_cfg["lambda_dish"]),
                              class_pos_weight=pos_weight)
    task_keys = ("ingredient", "item_mass", "dish")
    layer_parameters = [parameter for parameter in model.encoder.backbone.encoder.layers[11].parameters()
                        if parameter.requires_grad]
    if not layer_parameters:
        raise ValueError("Checkpoint config does not unfreeze ViT layer 11")
    vectors, norms = {}, {}
    lambdas = {"ingredient": float(train_cfg["lambda_cls"]),
               "item_mass": float(train_cfg["lambda_item"]),
               "dish": float(train_cfg["lambda_dish"])}
    for index, key in enumerate(task_keys):
        gradients = torch.autograd.grad(losses[key] * lambdas[key], layer_parameters,
                                        retain_graph=index < len(task_keys) - 1, allow_unused=True)
        norms[key], vectors[key] = _vector_norm_and_flat(gradients)
    cosines = {}
    for index, first in enumerate(task_keys):
        for second in task_keys[index + 1:]:
            left, right = vectors[first], vectors[second]
            denom = left.norm() * right.norm()
            cosines[f"{first}_vs_{second}"] = float(torch.dot(left, right) / denom) if denom > 0 else None
    result = {"checkpoint": str(checkpoint_path), "split": "train",
              "train_examples": batch["dish_id"], "batch_size": len(batch["dish_id"]),
              "classification_loss_kind": train_cfg.get("classification_loss", "bce"),
              "loss_components": {key: float(losses[key].detach()) for key in ("total", *task_keys)},
              "lambda_weighted_encoder_layer11_gradient_norms": norms,
              "pairwise_cosines": cosines,
              "note": "Single deterministic evaluation-transform train batch; diagnostic only, not a model-selection metric."}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.batch_size)


if __name__ == "__main__":
    main()
