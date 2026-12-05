"""Real-train-batch forward/backward and tiny overfit check for B4-Joint."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foodlens.datasets.nutrition5k import (Nutrition5kDataset, build_ingredient_vocab,
                                           collate_nutrition, load_split)
from foodlens.datasets.transforms import build_transforms
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.training.nutrition_objectives import (B4TargetStats, b4_multitask_loss,
                                                    build_b4_class_pos_weight,
                                                    build_b4_joint_mass_stats)
from foodlens.training.train_a1 import _autocast, load_config, pick_device


def grad_norm(parameters):
    values = [parameter.grad.detach().float().norm() for parameter in parameters if parameter.grad is not None]
    return float(torch.stack(values).norm()) if values else 0.0


def main():
    config = load_config(ROOT / "configs/b4_nutrition5k_joint.yaml")
    device = pick_device(config["device"])
    records = load_split(config["paths"]["annotations_dir"], "train")
    vocab = build_ingredient_vocab(records)
    stats = B4TargetStats.load(config["paths"]["target_stats"])
    checkpoint_path = ROOT / "checkpoints/b4_nutrition5k_student_pos_weight_raw/best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = config["model"]
    model = B4NutritionNet(len(vocab), backbone_name=model_cfg["backbone_name"],
                           dropout=model_cfg["dropout"], pretrained=False,
                           unfreeze_layers=model_cfg["unfreeze_layers"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.set_encoder_trainable_layers(model_cfg["unfreeze_layers"])
    joint_stats = build_b4_joint_mass_stats(records, vocab,
        max_mass_multiplier=float(config["training"]["joint_mass"]["max_mass_multiplier"]))
    class_weights = build_b4_class_pos_weight(
        records, vocab,
        exponent=float(config["training"]["class_pos_weight_exponent"]),
        maximum=float(config["training"]["class_pos_weight_max"]),
        smoothing=float(config["training"]["class_pos_weight_smoothing"]),
        normalize_mean=bool(config["training"]["class_pos_weight_normalize_mean"])).to(device)
    transform, _ = build_transforms(int(config["data"]["image_size"]))
    dataset = Nutrition5kDataset(records[:4], config["paths"]["image_root"], vocab, transform)
    batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_nutrition)))
    batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value
             for key, value in batch.items()}
    amp = device.type == "cuda" and bool(config["training"]["amp"])
    amp_dtype = torch.float16 if config["training"]["amp_dtype"] == "float16" else torch.bfloat16
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    step_losses = []
    for step in range(4):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp, amp_dtype):
            outputs = model(batch["image"])
            losses = b4_multitask_loss(
                outputs, batch, stats, lambda_cls=1.0, lambda_item=1.0, lambda_dish=1.0,
                class_pos_weight=class_weights,
                lambda_joint_mass=float(config["training"]["lambda_joint_mass"]),
                joint_mass_stats=joint_stats,
                joint_mass_delta=float(config["training"]["joint_mass_delta"]))
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError(f"Non-finite total loss at smoke step {step}")
        losses["total"].backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Non-finite gradient at smoke step {step}: {name}")
        step_losses.append({key: float(value.detach()) for key, value in losses.items()
                            if key != "soft_mass_g"})
        if step == 0:
            branch_norms = {
                "ingredient_head": grad_norm(model.ingredient_head.parameters()),
                "item_mass_head": grad_norm(model.item_mass_head.parameters()),
                "dish_head": grad_norm(model.dish_nutrition_head.parameters()),
                "encoder": grad_norm(model.encoder.parameters()),
            }
        optimizer.step()
    print(json.dumps({"device": str(device), "checkpoint": str(checkpoint_path),
                      "batch_size": len(dataset), "joint_stats_train_only": joint_stats,
                      "lambda_joint_mass": config["training"]["lambda_joint_mass"],
                      "step_losses": step_losses, "gradient_norms_step0": branch_norms,
                      "all_losses_and_gradients_finite": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
