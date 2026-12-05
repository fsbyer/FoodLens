"""Run real-image B1/B4 forward, backward and small-sample overfit checks."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import (Nutrition5kDataset, build_ingredient_vocab,
                                           collate_nutrition, load_split)
from foodlens.datasets.nutrition_json import (NutritionJsonDataset, NutritionJsonTokenizer,
                                              collate_nutrition_json)
from foodlens.datasets.transforms import build_transforms
from foodlens.models.b1_structured_json import B1StructuredJsonGenerator, load_a3_compatible_weights
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.training.nutrition_objectives import B4TargetStats, b4_multitask_loss
from foodlens.training.train_a1 import load_config, pick_device, seed_everything


def _amp(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)


def _b1_loss(model, batch, tokenizer, device):
    images = batch["image"].to(device)
    inputs = batch["decoder_input_ids"].to(device)
    targets = batch["target_ids"].to(device)
    with _amp(device):
        logits = model(images, inputs)
    return F.cross_entropy(logits.float().reshape(-1, len(tokenizer.tokens)), targets.reshape(-1),
                           ignore_index=tokenizer.pad_id)


def run(args):
    config = load_config(args.config)
    seed = int(config["seed"])
    seed_everything(seed)
    device = pick_device(config["device"])
    paths = config["paths"]
    data_cfg = config["data"]
    train_records = load_split(paths["annotations_dir"], "train")[:args.samples]
    if len(train_records) < 2:
        raise ValueError("At least two real training records are required")
    train_transform, _ = build_transforms(int(data_cfg["image_size"]))
    result = {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "seed": seed, "train_records_used": len(train_records),
              "source_split": "train", "real_images": True, "checks": {}}

    tokenizer = NutritionJsonTokenizer.load(paths["tokenizer"])
    b1_dataset = NutritionJsonDataset(train_records, paths["image_root"], tokenizer, train_transform)
    b1_loader = DataLoader(b1_dataset, batch_size=min(2, len(b1_dataset)), shuffle=False,
                           collate_fn=partial(collate_nutrition_json, pad_id=tokenizer.pad_id,
                                              max_length=int(data_cfg["max_sequence_length"])), num_workers=0)
    b1_batch = next(iter(b1_loader))
    torch.hub.set_dir(str(paths["weights_cache_dir"]))
    b1 = B1StructuredJsonGenerator(
        len(tokenizer.tokens), tokenizer.pad_id, d_model=int(config["model"]["d_model"]),
        num_heads=int(config["model"]["num_heads"]),
        decoder_layers=int(config["model"]["decoder_layers"]),
        feedforward_dim=int(config["model"]["feedforward_dim"]),
        max_length=int(data_cfg["max_sequence_length"]), dropout=float(config["model"]["dropout"]),
        pretrained=False, backbone_name=str(config["model"]["backbone_name"])).to(device)
    transfer = load_a3_compatible_weights(b1, paths["a3_init_checkpoint"])
    b1.set_encoder_trainable_layers(())
    b1.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    b1_optimizer = torch.optim.AdamW(b1.decoder_parameters(), lr=1e-4)
    initial_b1 = float(_b1_loss(b1, b1_batch, tokenizer, device).detach())
    b1_optimizer.zero_grad(set_to_none=True)
    loss = _b1_loss(b1, b1_batch, tokenizer, device)
    if not torch.isfinite(loss):
        raise RuntimeError(f"B1 real-data loss is not finite: {loss.item()}")
    loss.backward()
    b1_gradients = sum(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                       for parameter in b1.parameters())
    if b1_gradients == 0:
        raise RuntimeError("B1 real-data backward pass produced no finite gradients")
    b1_optimizer.step()
    b1_overfit_losses = [initial_b1]
    for _ in range(args.overfit_steps - 1):
        b1_optimizer.zero_grad(set_to_none=True)
        b1_loss = _b1_loss(b1, b1_batch, tokenizer, device)
        b1_loss.backward()
        torch.nn.utils.clip_grad_norm_(b1.parameters(), 1.0)
        b1_optimizer.step()
        b1_overfit_losses.append(float(b1_loss.detach()))
    b1.eval()
    with torch.inference_mode(), _amp(device):
        b1_final_logits = b1(b1_batch["image"].to(device), b1_batch["decoder_input_ids"].to(device))
        b1_final = float(_b1_loss(b1, b1_batch, tokenizer, device))
    result["checks"]["b1"] = {
        "a3_weights_loaded": transfer["loaded_key_count"],
        "real_forward_shape": list(b1_final_logits.shape),
        "finite_gradient_parameters": int(b1_gradients), "overfit_eval_loss_initial": initial_b1,
        "overfit_eval_loss_final": b1_final, "overfit_losses": b1_overfit_losses,
        "loss_decreased": b1_final < initial_b1,
        "peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
    }
    del b1, b1_optimizer, b1_dataset, b1_loader, b1_batch
    if device.type == "cuda":
        torch.cuda.empty_cache()

    b4_config = load_config(args.b4_config)
    b4_paths = b4_config["paths"]
    b4_data_cfg = b4_config["data"]
    b4_train_cfg = b4_config["training"]
    full_train_records = load_split(b4_paths["annotations_dir"], "train")
    ingredient_vocab = build_ingredient_vocab(full_train_records)
    stats = B4TargetStats.load(b4_paths["target_stats"])
    _, b4_transform = build_transforms(int(b4_data_cfg["image_size"]))
    b4_dataset = Nutrition5kDataset(train_records, b4_paths["image_root"], ingredient_vocab, b4_transform)
    b4_loader = DataLoader(b4_dataset, batch_size=min(2, len(b4_dataset)), shuffle=False,
                           collate_fn=collate_nutrition, num_workers=0)
    b4_batch = next(iter(b4_loader))
    torch.hub.set_dir(str(b4_paths["weights_cache_dir"]))
    model_cfg = b4_config["model"]
    b4 = B4NutritionNet(len(ingredient_vocab), backbone_name=str(model_cfg.get("backbone_name", "vit_b_16")),
                        dropout=float(model_cfg.get("dropout", 0.2)), pretrained=True).to(device)
    b4.set_encoder_trainable_layers(())
    b4.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    b4_optimizer = torch.optim.AdamW(b4.head_parameters(), lr=3e-4)
    loss_weights = b4_train_cfg
    with _amp(device):
        b4_outputs = b4(b4_batch["image"].to(device))
    b4_losses = b4_multitask_loss(b4_outputs, b4_batch, stats,
                                  lambda_cls=float(loss_weights["lambda_cls"]),
                                  lambda_item=float(loss_weights["lambda_item"]),
                                  lambda_dish=float(loss_weights["lambda_dish"]))
    b4_initial = float(b4_losses["total"].detach())
    b4_gradients = 0
    b4_optimizer.zero_grad(set_to_none=True)
    b4_losses["total"].backward()
    b4_gradients = sum(parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
                       for parameter in b4.parameters())
    if b4_gradients == 0:
        raise RuntimeError("B4 real-data backward pass produced no finite gradients")
    b4_optimizer.step()
    b4_overfit_losses = [b4_initial]
    for _ in range(args.overfit_steps - 1):
        b4_optimizer.zero_grad(set_to_none=True)
        with _amp(device):
            outputs = b4(b4_batch["image"].to(device))
        losses = b4_multitask_loss(outputs, b4_batch, stats,
                                   lambda_cls=float(loss_weights["lambda_cls"]),
                                   lambda_item=float(loss_weights["lambda_item"]),
                                   lambda_dish=float(loss_weights["lambda_dish"]))
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(b4.parameters(), 1.0)
        b4_optimizer.step()
        b4_overfit_losses.append(float(losses["total"].detach()))
    b4.eval()
    with torch.inference_mode(), _amp(device):
        final_outputs = b4(b4_batch["image"].to(device))
    b4_final_losses = b4_multitask_loss(final_outputs, b4_batch, stats,
                                       lambda_cls=float(loss_weights["lambda_cls"]),
                                       lambda_item=float(loss_weights["lambda_item"]),
                                       lambda_dish=float(loss_weights["lambda_dish"]))
    b4_final = float(b4_final_losses["total"])
    result["checks"]["b4"] = {
        "real_forward_shapes": {key: list(value.shape) for key, value in b4_outputs.items()
                                 if isinstance(value, torch.Tensor)},
        "finite_total_loss": math.isfinite(b4_initial), "finite_gradient_parameters": int(b4_gradients),
        "overfit_loss_initial": b4_initial, "overfit_loss_final": b4_final,
        "overfit_losses": b4_overfit_losses, "loss_decreased": b4_final < b4_initial,
        "peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
    }
    if not result["checks"]["b4"]["finite_total_loss"]:
        raise RuntimeError("B4 real-data loss is not finite")
    output = b4_paths["output_dir"].parent / "preflight" / "real_data_forward_backward_overfit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **result}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/b1_nutrition5k_student.yaml"))
    parser.add_argument("--b4-config", type=Path, default=Path("configs/b4_nutrition5k_student.yaml"))
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--overfit-steps", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
