"""Preflight OpenCLIP's official preprocessing and A3-CLIP train gradients."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.food500_cap import CaptionTrainDataset, collate_train
from foodlens.datasets.transforms import build_transforms
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary
from foodlens.training.train_a1 import load_config, load_records_jsonl


def run(args):
    config = load_config(args.config)
    if config["data"].get("transform_profile") != "open_clip_vit_b16":
        raise ValueError("Preflight requires data.transform_profile=open_clip_vit_b16")
    if config["model"].get("backbone_name") != "clip_vit_b_16":
        raise ValueError("Preflight requires the OpenCLIP ViT-B/16 backbone")

    processed = config["paths"]["processed_dir"]
    image_root = config["paths"]["images_dir"]
    train_records = load_records_jsonl(processed / "train.jsonl")
    val_records = load_records_jsonl(processed / "val.jsonl")
    train_transform, eval_transform = build_transforms(
        int(config["data"]["image_size"]), profile="open_clip_vit_b16")

    import open_clip
    from open_clip.transform import PreprocessCfg, image_transform_v2

    open_clip_model = open_clip.get_model_config("ViT-B-16-quickgelu")
    weight_cfg = open_clip.get_pretrained_cfg("ViT-B-16-quickgelu", "openai")
    official_cfg = PreprocessCfg(
        size=open_clip_model["vision_cfg"]["image_size"],
        mean=weight_cfg["mean"], std=weight_cfg["std"],
        interpolation=weight_cfg["interpolation"], resize_mode=weight_cfg["resize_mode"])
    official_eval = image_transform_v2(official_cfg, is_train=False)
    val_path = image_root / val_records[0]["filename"]
    val_image = Image.open(val_path).convert("RGB")
    eval_tensor = eval_transform(val_image)
    official_tensor = official_eval(val_image)
    preprocessing_equal = torch.equal(eval_tensor, official_tensor)
    if not preprocessing_equal:
        raise AssertionError("Project eval transform differs from OpenCLIP official eval transform")

    vocab = Vocabulary.load(config["paths"]["processed_dir"] / "vocab.json")
    train_dataset = CaptionTrainDataset(train_records[:1], image_root, vocab, train_transform,
                                        int(config["data"]["max_caption_length"]))
    images, tokens, _ = collate_train([train_dataset[0]], pad_id=vocab.pad_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=True).to(device)
    images, tokens = images.to(device), tokens.to(device)
    model.set_encoder_trainable_layers([])
    model.train()
    logits = model(images, tokens[:, :-1])
    if logits.shape[:2] != tokens[:, 1:].shape:
        raise AssertionError(f"Unexpected decoder logits shape: {tuple(logits.shape)}")
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1),
                           ignore_index=vocab.pad_id)
    loss.backward()
    frozen_ok = all(parameter.grad is None for parameter in model.encoder.parameters())
    decoder_grad_ok = all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                          for parameter in model.decoder_parameters() if parameter.requires_grad)

    model.zero_grad(set_to_none=True)
    model.set_encoder_trainable_layers(config["model"].get("unfreeze_layers", []))
    model.train()
    tune_logits = model(images, tokens[:, :-1])
    tune_loss = F.cross_entropy(tune_logits.reshape(-1, tune_logits.shape[-1]),
                                tokens[:, 1:].reshape(-1), ignore_index=vocab.pad_id)
    tune_loss.backward()
    encoder_grad_ok = any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                          for parameter in model.encoder.parameters())
    memory, grid = model.encode(images)
    result = {
        "config": str(args.config.resolve()), "split_used_for_gradient_check": "train",
        "validation_image_for_preprocess_check": val_records[0]["filename"],
        "validation_image_source_size": list(val_image.size),
        "validation_tensor_shape": list(eval_tensor.shape),
        "official_eval_transform_exact_match": preprocessing_equal,
        "open_clip": {"version": open_clip.__version__, "model": "ViT-B-16-quickgelu",
                      "pretrained_tag": "openai", "image_size": official_cfg.size,
                      "interpolation": official_cfg.interpolation,
                      "resize_mode": official_cfg.resize_mode,
                      "mean": list(official_cfg.mean), "std": list(official_cfg.std)},
        "train_transform": "RandomResizedCrop(224, scale=(0.9,1.0), ratio=(0.75,1.3333), bicubic, antialias=True) -> RGB -> ToTensor -> CLIP Normalize",
        "eval_transform": "Resize(shortest side=224, bicubic, antialias=True) -> CenterCrop(224) -> RGB -> ToTensor -> CLIP Normalize",
        "device": str(device),
        "train_sample": train_records[0]["filename"],
        "encoder_memory_shape": list(memory.shape), "grid_shape": list(grid),
        "encoder_memory_finite": bool(torch.isfinite(memory).all()),
        "frozen_encoder_no_grad": frozen_ok,
        "frozen_phase_decoder_grad_finite": decoder_grad_ok,
        "unfrozen_last_layer_encoder_grad_finite": encoder_grad_ok,
        "frozen_phase_loss": float(loss.detach()),
        "unfrozen_phase_loss": float(tune_loss.detach()),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
        "scope": "One train-image forward/backward and one validation-image preprocessing check; no optimizer step or test data.",
    }
    if not (frozen_ok and decoder_grad_ok and encoder_grad_ok and result["encoder_memory_finite"]):
        raise AssertionError("A3-CLIP preflight gradient/finite checks did not all pass")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/a3_clip_food500_officialprep_8gb.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/a3_clip_food500_officialprep_8gb/preflight.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
