"""Single-GPU QLoRA SFT for Qwen3-VL-8B-Instruct (run on cloud only)."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
MAX_NONFINITE_EVENTS_PER_EPOCH = 3
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from qwen3vl_cloud_common import (MODEL_ID, evaluate_rows, image_path, input_tensors,
                                 load_model, load_processor, read_jsonl)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A process may have been stopped while appending the final event.
            continue
    return rows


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
        # Resume the active continuation phase (restoring its optimizer/scheduler).
        # This takes precedence over the phase's configured initial_adapter.
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    elif args.initial_adapter:
        # Start a new optimization phase from adapter weights only. AdamW,
        # scheduler and epoch counters below are intentionally initialized fresh.
        model = PeftModel.from_pretrained(model, args.initial_adapter, is_trainable=True)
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
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable_names:
        raise RuntimeError("The loaded QLoRA adapter has no trainable parameters")
    if (args.initial_adapter or args.resume) and not any("lora_" in name.lower() for name in trainable_names):
        raise RuntimeError("No trainable LoRA parameters were found after loading the adapter")
    processor = load_processor(args.model_id, min_pixels=args.min_pixels, max_pixels=args.max_pixels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir = args.data_dir.resolve()
    args.image_root = args.image_root.resolve()
    run_config = {key: (str(value) if isinstance(value, Path) else value)
                  for key, value in vars(args).items()}
    run_config["max_nonfinite_events_per_epoch"] = MAX_NONFINITE_EVENTS_PER_EPOCH
    _write_json(args.output_dir / "run_config.json", run_config)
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
    successful_updates = 0
    total_skipped_windows = 0
    if args.resume:
        state_path = Path(args.resume) / "trainer_state.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing resumable trainer state: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["completed_epochs"])
        best_cider = float(state["best_cider"])
        successful_updates = int(state.get("successful_updates", scheduler.last_epoch))
        total_skipped_windows = int(state.get("total_skipped_windows", 0))
        if int(scheduler.last_epoch) != successful_updates:
            raise RuntimeError(
                "Checkpoint scheduler step count does not match successful optimizer updates: "
                f"scheduler={scheduler.last_epoch}, updates={successful_updates}"
            )
        rng.setstate(state["rng"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        # The checkpoint is the source of truth if a process stopped after logging
        # an epoch but before its atomic trainer-state commit.
        if history_path.is_file():
            committed = []
            for line in history_path.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Ignore a possibly truncated final log line.
                if int(entry.get("epoch", 0)) <= start_epoch:
                    committed.append(json.dumps(entry, ensure_ascii=False))
            history_tmp = history_path.with_suffix(".tmp")
            history_tmp.write_text("\n".join(committed) + ("\n" if committed else ""), encoding="utf-8")
            history_tmp.replace(history_path)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_rows = list(train_rows)
        rng.shuffle(epoch_rows)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss = 0.0
        seen = 0
        epoch_number = epoch + 1
        anomaly_rows = _read_jsonl(args.output_dir / "nonfinite_events.jsonl")
        prior_epoch_events = [event for event in anomaly_rows if event.get("epoch") == epoch_number]
        epoch_anomaly_count = len(prior_epoch_events)
        epoch_skipped_windows = sum(
            event.get("kind") in {"nonfinite_loss", "nonfinite_gradient", "nonfinite_gradient_norm"}
            for event in prior_epoch_events)
        epoch_discarded_samples = sum(
            int(event.get("discarded_sample_count", 0)) for event in prior_epoch_events)
        total_skipped_windows += epoch_skipped_windows
        if epoch_anomaly_count > MAX_NONFINITE_EVENTS_PER_EPOCH:
            raise FloatingPointError(
                f"Epoch {epoch_number} already exceeded {MAX_NONFINITE_EVENTS_PER_EPOCH} "
                "non-finite events in a previous interrupted attempt."
            )
        started = time.perf_counter()
        epoch_lr_start = float(optimizer.param_groups[0]["lr"])
        epoch_lr_max = epoch_lr_start
        progress = tqdm(enumerate(epoch_rows), total=len(epoch_rows), desc=f"QLoRA epoch {epoch + 1}/{args.epochs}")
        window_aborted = False
        window_loss_sum = 0.0
        window_seen = 0
        epoch_successful_updates = 0

        def record_nonfinite(kind, index, row, window_rows, detail):
            nonlocal epoch_anomaly_count, epoch_skipped_windows, total_skipped_windows
            nonlocal epoch_discarded_samples
            epoch_anomaly_count += 1
            is_skipped_window = kind in {
                "nonfinite_loss", "nonfinite_gradient", "nonfinite_gradient_norm"
            }
            epoch_discarded = len(window_rows) if is_skipped_window else 0
            if is_skipped_window:
                epoch_skipped_windows += 1
                total_skipped_windows += 1
                epoch_discarded_samples += epoch_discarded
            event = {
                "epoch": epoch_number,
                "anomaly_number_in_epoch": epoch_anomaly_count,
                "kind": kind,
                "sample_index": index + 1,
                "dish_id": row["dish_id"],
                "image": row["image"],
                "window_index": index // args.grad_accum_steps + 1,
                "window_sample_count": len(window_rows),
                "window_samples": [{"dish_id": item["dish_id"], "image": item["image"]}
                                   for item in window_rows],
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "detail": str(detail),
                "discarded_sample_count": epoch_discarded,
                "optimizer_step_skipped": is_skipped_window,
                "optimizer_step_attempted": not is_skipped_window,
                "scheduler_step_skipped": True,
                "gradient_clip_error_if_nonfinite": True,
                "max_nonfinite_events_per_epoch": MAX_NONFINITE_EVENTS_PER_EPOCH,
            }
            anomaly_path = args.output_dir / "nonfinite_events.jsonl"
            with anomaly_path.open("a+b") as stream:
                stream.seek(0, os.SEEK_END)
                if stream.tell() > 0:
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) != b"\n":
                        stream.seek(0, os.SEEK_END)
                        stream.write(b"\n")
                stream.seek(0, os.SEEK_END)
                stream.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            print(json.dumps(event, ensure_ascii=False), flush=True)
            if epoch_anomaly_count > MAX_NONFINITE_EVENTS_PER_EPOCH:
                raise FloatingPointError(
                    f"Exceeded {MAX_NONFINITE_EVENTS_PER_EPOCH} non-finite events in epoch "
                    f"{epoch_number}; the 4th event is recorded and training stops."
                )

        for index, row in progress:
            group_start = (index // args.grad_accum_steps) * args.grad_accum_steps
            group_size = min(args.grad_accum_steps, len(epoch_rows) - group_start)
            if index == group_start:
                window_aborted = False
                window_loss_sum = 0.0
                window_seen = 0
            window_rows = epoch_rows[group_start:group_start + group_size]
            if window_aborted:
                progress.set_postfix(loss=f"{weighted_loss / max(1, seen):.4f}", window="discarded")
                continue

            with Image.open(image_path(args.image_root, row["image"])) as source:
                image = source.convert("RGB")
            inputs, prefix_length = input_tensors(processor, image, row["prompt"], answer=row["target_json"])
            inputs = {key: value.to(model.device) if isinstance(value, torch.Tensor) else value
                      for key, value in inputs.items()}
            labels = inputs["input_ids"].clone()
            labels[:, :prefix_length] = -100
            labels[inputs["attention_mask"] == 0] = -100
            outputs = model(**inputs, labels=labels, use_cache=False)
            if not torch.isfinite(outputs.loss).all():
                optimizer.zero_grad(set_to_none=True)
                window_aborted = True
                record_nonfinite("nonfinite_loss", index, row, window_rows,
                                 f"loss={outputs.loss.detach().float().cpu().item()}")
                continue

            loss = outputs.loss / group_size
            loss.backward()
            window_loss_sum += float(outputs.loss.detach())
            window_seen += 1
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
                    message = str(exc).lower()
                    gradients_nonfinite = any(
                        parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                        for parameter in trainable
                    )
                    if gradients_nonfinite or "non-finite" in message or "nonfinite" in message:
                        optimizer.zero_grad(set_to_none=True)
                        window_aborted = True
                        record_nonfinite("nonfinite_gradient", index, row, window_rows, exc)
                        continue
                    raise FloatingPointError(
                        f"Gradient clipping failed for a non-numeric runtime error: "
                        f"epoch={epoch_number}, sample={index + 1}, lr={optimizer.param_groups[0]['lr']}"
                    ) from exc

                if not torch.isfinite(torch.as_tensor(grad_norm)).all():
                    optimizer.zero_grad(set_to_none=True)
                    window_aborted = True
                    record_nonfinite("nonfinite_gradient_norm", index, row, window_rows,
                                     f"grad_norm={grad_norm}")
                    continue

                optimizer.step()

                for name, param in model.named_parameters():
                    if param.requires_grad:
                        if not torch.isfinite(param).all():
                            record_nonfinite("nonfinite_parameter_after_optimizer_step", index, row,
                                             window_rows,
                                             f"parameter={name}; optimizer step already occurred; stopping")
                            raise FloatingPointError(
                                f"Non-finite parameter after update: "
                                f"epoch={epoch + 1}, "
                                f"sample={index + 1}, "
                                f"parameter={name}"
                            )
                scheduler.step()
                successful_updates += 1
                epoch_successful_updates += 1
                epoch_lr_max = max(epoch_lr_max, float(optimizer.param_groups[0]["lr"]))
                weighted_loss += window_loss_sum
                seen += window_seen
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{weighted_loss / max(1, seen):.4f}")

        epoch_dir = args.output_dir / f"epoch_{epoch + 1:02d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)
        if args.skip_training_validation:
            # The continuation phase is selected only after BF16 inference for both
            # saved adapters. Avoid generating with the NF4 training model here.
            row_metrics = {
                "epoch": epoch + 1,
                "train_loss_per_example": weighted_loss / max(1, seen),
                "epoch_seconds": time.perf_counter() - started,
                "learning_rate_start": epoch_lr_start,
                "learning_rate_max": epoch_lr_max,
                "learning_rate_end": float(optimizer.param_groups[0]["lr"]),
                "successful_updates": successful_updates,
                "successful_updates_this_epoch": epoch_successful_updates,
                "scheduler_steps_completed": int(scheduler.last_epoch),
                "nonfinite_events_this_epoch": epoch_anomaly_count,
                "skipped_windows_this_epoch": epoch_skipped_windows,
                "discarded_samples_this_epoch": epoch_discarded_samples,
                "samples_used_for_updates_this_epoch": seen,
                "training_validation_skipped": True,
                "selection_metric": "deferred_to_bf16_validation",
                "selected_checkpoint": False,
            }
            selected = False
        else:
            model.eval()
            val_dir = epoch_dir / "validation"
            metrics, _ = evaluate_rows(model, processor, val_rows, args.image_root, val_dir,
                                       max_new_tokens=args.max_new_tokens)
            model.train()
            row_metrics = {"epoch": epoch + 1,
                           "train_loss_per_example": weighted_loss / max(1, seen),
                           "epoch_seconds": time.perf_counter() - started,
                           "learning_rate_start": epoch_lr_start,
                           "learning_rate_max": epoch_lr_max,
                           "learning_rate_end": float(optimizer.param_groups[0]["lr"]),
                           "successful_updates": successful_updates,
                           "successful_updates_this_epoch": epoch_successful_updates,
                           "scheduler_steps_completed": int(scheduler.last_epoch),
                           "nonfinite_events_this_epoch": epoch_anomaly_count,
                           "skipped_windows_this_epoch": epoch_skipped_windows,
                           "discarded_samples_this_epoch": epoch_discarded_samples,
                           "samples_used_for_updates_this_epoch": seen,
                           "training_validation_skipped": False,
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
                 "successful_updates": successful_updates,
                 "total_skipped_windows": total_skipped_windows,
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
    parser.add_argument("--initial-adapter", type=Path,
                        help="Load adapter weights for a fresh phase with a new optimizer and scheduler.")
    parser.add_argument("--skip-training-validation", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Skip NF4 generation validation; evaluate saved adapters later in BF16.")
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
    for name in ("data_dir", "image_root", "output_dir", "resume", "initial_adapter"):
        value = getattr(args, name)
        if value is not None:
            path = Path(value)
            setattr(args, name, path if path.is_absolute() else (PROJECT / path).resolve())
    train(args)


if __name__ == "__main__":
    main()
