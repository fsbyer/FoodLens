"""Measure B4 shared-encoder task gradients across several fixed training batches."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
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


def _summary(values):
    if not values:
        return {"mean": None, "std": None, "min": None, "max": None}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {"mean": mean, "std": math.sqrt(variance), "min": min(values), "max": max(values)}


def run(args):
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")
    vocab = build_ingredient_vocab(train_records)
    stats = B4TargetStats.from_dict(checkpoint["target_stats"])
    _, transform = build_transforms(int(data_cfg["image_size"]))
    selected = train_records[:args.batch_size * args.batches]
    dataset = Nutrition5kDataset(selected, paths["image_root"], vocab, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate_nutrition)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = B4NutritionNet(len(vocab), backbone_name=str(model_cfg["backbone_name"]),
                           dropout=float(model_cfg["dropout"]), pretrained=False,
                           unfreeze_layers=model_cfg.get("unfreeze_layers", ())).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    layer_parameters = [parameter for parameter in model.encoder.backbone.encoder.layers[11].parameters()
                        if parameter.requires_grad]
    if not layer_parameters:
        raise ValueError("Checkpoint config does not unfreeze ViT layer 11")

    pos_weight_values = train_cfg.get("class_pos_weight_values")
    pos_weight = (torch.tensor(pos_weight_values, dtype=torch.float32, device=device)
                  if pos_weight_values else None)
    lambdas = {"ingredient": float(train_cfg["lambda_cls"]),
               "item_mass": float(train_cfg["lambda_item"]),
               "dish": float(train_cfg["lambda_dish"])}
    norms = defaultdict(list)
    cosines = defaultdict(list)
    loss_means = defaultdict(list)
    batch_rows = []

    for batch_index, batch in enumerate(loader):
        batch = {key: value.to(device) if torch.is_tensor(value) else value
                 for key, value in batch.items()}
        outputs = model(batch["image"])
        losses = b4_multitask_loss(outputs, batch, stats,
                                  lambda_cls=lambdas["ingredient"],
                                  lambda_item=lambdas["item_mass"],
                                  lambda_dish=lambdas["dish"],
                                  class_pos_weight=pos_weight)
        task_keys = ("ingredient", "item_mass", "dish")
        vectors = {}
        batch_norms = {}
        for index, key in enumerate(task_keys):
            gradients = torch.autograd.grad(losses[key], layer_parameters,
                                            retain_graph=index < len(task_keys) - 1,
                                            allow_unused=True)
            vector = torch.cat([gradient.detach().float().reshape(-1)
                                for gradient in gradients if gradient is not None])
            vectors[key] = vector
            weighted_norm = float((vector * lambdas[key]).norm())
            batch_norms[key] = weighted_norm
            norms[key].append(weighted_norm)
            loss_means[key].append(float(losses[key].detach()))
        batch_cosines = {}
        for index, first in enumerate(task_keys):
            for second in task_keys[index + 1:]:
                left, right = vectors[first], vectors[second]
                denom = left.norm() * right.norm()
                value = float(torch.dot(left, right) / denom) if denom > 0 else None
                name = f"{first}_vs_{second}"
                batch_cosines[name] = value
                if value is not None:
                    cosines[name].append(value)
        batch_rows.append({"batch_index": batch_index,
                           "dish_ids": batch["dish_id"],
                           "unweighted_loss_components": {key: float(losses[key].detach()) for key in task_keys},
                           "lambda_weighted_encoder_gradient_norms": batch_norms,
                           "pairwise_gradient_cosines": batch_cosines})
        del outputs, losses, vectors, batch

    result = {
        "checkpoint": str(checkpoint_path), "split": "train",
        "fixed_batch_protocol": f"First {len(selected)} train records in file order; {args.batches} consecutive batches of {args.batch_size}; deterministic evaluation transform; eval mode to disable dropout.",
        "classification_loss": train_cfg.get("classification_loss", "bce"),
        "lambdas": lambdas,
        "gradient_layer": "shared ViT encoder layer 11",
        "task_loss_means_across_batches": {key: _summary(values) for key, values in loss_means.items()},
        "lambda_weighted_gradient_norms_across_batches": {key: _summary(values) for key, values in norms.items()},
        "pairwise_gradient_cosines_across_batches": {key: _summary(values) for key, values in cosines.items()},
        "batches": batch_rows,
        "note": "Descriptive gradient audit on training records only; not a training run, validation metric, or model-selection signal.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "batches"},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/b4_nutrition5k_student_pos_weight_raw/best.pt")
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/b4_final_local/multibatch_gradients.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
