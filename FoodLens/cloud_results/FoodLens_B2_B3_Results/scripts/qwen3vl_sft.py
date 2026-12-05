"""Single-GPU QLoRA SFT for Qwen3-VL-8B-Instruct (run on cloud only)."""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from qwen3vl_cloud_common import (MODEL_ID, evaluate_rows, image_path, input_tensors,
                                 load_model, load_processor, read_jsonl)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train(args):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("This QLoRA script is for the rented cloud GPU; no local CPU fallback is provided.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    train_rows = read_jsonl(args.data_dir / "train.jsonl")
    val_rows = read_jsonl(args.data_dir / "val.jsonl")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, quantization_config=quant_config, torch_dtype=dtype,
        device_map="auto", attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if args.resume:
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        lora = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          bias="none", task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lora)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    processor = load_processor(args.model_id, min_pixels=args.min_pixels, max_pixels=args.max_pixels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir = args.data_dir.resolve()
    args.image_root = args.image_root.resolve()
    _write_json(args.output_dir / "run_config.json", {
        key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()})
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                                  lr=args.learning_rate, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_rows) / args.grad_accum_steps)
    total_updates = updates_per_epoch * args.epochs
    warmup_updates = max(1, int(total_updates * args.warmup_ratio))

    def lr_scale(step):
        if step < warmup_updates:
            return (step + 1) / warmup_updates
        progress = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    rng = random.Random(args.seed)
    start_epoch = 0
    history_path = args.output_dir / "history.jsonl"
    best_cider = float("-inf")
    if args.resume:
        state_path = Path(args.resume) / "trainer_state.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing resumable trainer state: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["completed_epochs"])
        best_cider = float(state["best_cider"])
        rng.setstate(state["rng"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_rows = list(train_rows)
        rng.shuffle(epoch_rows)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss = 0.0
        seen = 0
        started = time.perf_counter()
        progress = tqdm(enumerate(epoch_rows), total=len(epoch_rows), desc=f"QLoRA epoch {epoch + 1}/{args.epochs}")
        for index, row in progress:
            with Image.open(image_path(args.image_root, row["image"])) as source:
                image = source.convert("RGB")
            inputs, prefix_length = input_tensors(processor, image, row["prompt"], answer=row["target_json"])
            inputs = {key: value.to(model.device) if isinstance(value, torch.Tensor) else value
                      for key, value in inputs.items()}
            labels = inputs["input_ids"].clone()
            labels[:, :prefix_length] = -100
            labels[inputs["attention_mask"] == 0] = -100
            outputs = model(**inputs, labels=labels, use_cache=False)
            group_start = (index // args.grad_accum_steps) * args.grad_accum_steps
            group_size = min(args.grad_accum_steps, len(epoch_rows) - group_start)
            if not torch.isfinite(outputs.loss).all():
                raise FloatingPointError(
                    f"Non-finite loss: epoch={epoch + 1}, "
                    f"sample={index + 1}, "
                    f"dish_id={row['dish_id']}, "
                    f"image={row['image']}"
                )

            loss = outputs.loss / group_size
            loss.backward()
            weighted_loss += float(outputs.loss.detach())
            seen += 1
            if (index + 1) % args.grad_accum_steps == 0 or index + 1 == len(epoch_rows):
                trainable = [
                    p for p in model.parameters()
                    if p.requires_grad
                ]

                try:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable,
                        args.grad_clip,
                        error_if_nonfinite=True,
                    )
                except RuntimeError as exc:
                    raise FloatingPointError(
                        f"Gradient clipping failed: epoch={epoch + 1}, "
                        f"sample={index + 1}, "
                        f"dish_id={row['dish_id']}, "
                        f"image={row['image']}, "
                        f"lr={optimizer.param_groups[0]['lr']}"
                    ) from exc

                optimizer.step()

                for name, param in model.named_parameters():
                    if param.requires_grad:
                        if not torch.isfinite(param).all():
                            raise FloatingPointError(
                                f"Non-finite parameter after update: "
                                f"epoch={epoch + 1}, "
                                f"sample={index + 1}, "
                                f"parameter={name}"
                            )
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{weighted_loss / max(1, seen):.4f}")

        epoch_dir = args.output_dir / f"epoch_{epoch + 1:02d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)
        model.eval()
        val_dir = epoch_dir / "validation"
        metrics, _ = evaluate_rows(model, processor, val_rows, args.image_root, val_dir,
                                   max_new_tokens=args.max_new_tokens)
        model.train()
        row_metrics = {"epoch": epoch + 1, "train_loss_per_example": weighted_loss / max(1, seen),
                       "epoch_seconds": time.perf_counter() - started,
                       "selection_metric": "CIDEr-D", "selected_checkpoint": False, **metrics}
        selected = float(metrics["CIDEr-D"]) > best_cider
        row_metrics["selected_checkpoint"] = selected
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row_metrics, ensure_ascii=False) + "\n")
        if selected:
            best_cider = float(metrics["CIDEr-D"])
            best_dir = args.output_dir / "best_adapter"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            _write_json(args.output_dir / "best_validation.json", row_metrics)

        state = {"completed_epochs": epoch + 1, "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "best_cider": best_cider,
                 "rng": rng.getstate(), "python_rng": random.getstate(),
                 "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        state_path = epoch_dir / "trainer_state.pt"
        temp_path = state_path.with_suffix(".tmp")
        torch.save(state, temp_path)
        temp_path.replace(state_path)
        print(json.dumps(row_metrics, ensure_ascii=False))
    model.config.use_cache = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/qwen3vl_qlora_cloud.yaml")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data/cloud_qwen3vl")
    parser.add_argument("--image-root", type=Path, default=PROJECT.parent)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/qwen3vl_qlora")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261202)
    import yaml

    preliminary, _ = parser.parse_known_args()
    if preliminary.config.is_file():
        with preliminary.config.open("r", encoding="utf-8") as stream:
            parser.set_defaults(**yaml.safe_load(stream))
    args = parser.parse_args()
    for name in ("data_dir", "image_root", "output_dir", "resume"):
        value = getattr(args, name)
        if value is not None:
            path = Path(value)
            setattr(args, name, path if path.is_absolute() else (PROJECT / path).resolve())
    train(args)


if __name__ == "__main__":
    main()
