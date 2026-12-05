"""Cloud-only one-sample load/inference or QLoRA forward-backward memory preflight."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from qwen3vl_cloud_common import (MODEL_ID, image_path, input_tensors, load_processor,
                                 read_jsonl)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Run this preflight on the rented CUDA GPU, not on the local workstation.")
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    args.data_dir = args.data_dir.resolve()
    args.image_root = args.image_root.resolve()
    row = read_jsonl(args.data_dir / "train.jsonl")[0]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if args.mode == "qlora":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id, quantization_config=quant, torch_dtype=dtype,
            device_map="auto", attn_implementation="sdpa")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        processor = load_processor(args.model_id, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
        with Image.open(image_path(args.image_root, row["image"])) as source:
            image = source.convert("RGB")
        inputs, prefix_length = input_tensors(processor, image, row["prompt"], answer=row["target_json"])
        inputs = {key: value.to(model.device) if isinstance(value, torch.Tensor) else value
                  for key, value in inputs.items()}
        labels = inputs["input_ids"].clone()
        labels[:, :prefix_length] = -100
        labels[inputs["attention_mask"] == 0] = -100
        model.train()
        loss = model(**inputs, labels=labels, use_cache=False).loss
        loss.backward()
        trainable_with_grad = sum(parameter.grad is not None for parameter in model.parameters()
                                  if parameter.requires_grad)
        result = {"mode": args.mode, "split": "train", "dish_id": row["dish_id"],
                  "backward_loss": float(loss.detach()), "trainable_parameters_with_grad": trainable_with_grad}
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id, torch_dtype=dtype, device_map="auto", attn_implementation="sdpa")
        processor = load_processor(args.model_id, min_pixels=args.min_pixels, max_pixels=args.max_pixels)
        with Image.open(image_path(args.image_root, row["image"])) as source:
            image = source.convert("RGB")
        inputs, prefix_length = input_tensors(processor, image, row["prompt"])
        inputs = {key: value.to(model.device) if isinstance(value, torch.Tensor) else value
                  for key, value in inputs.items()}
        output = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=args.max_new_tokens)
        text = processor.batch_decode(output[:, prefix_length:], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0]
        result = {"mode": args.mode, "split": "train", "dish_id": row["dish_id"],
                  "generated_chars": len(text), "generation_preview": text[:500]}
    result.update({"model_id": args.model_id, "dtype": str(dtype), "elapsed_seconds": time.perf_counter() - started,
                   "cuda_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "cuda_peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                   "gpu": torch.cuda.get_device_name(),
                   "gpu_total_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("zero-shot", "qlora"), required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data/cloud_qwen3vl")
    parser.add_argument("--image-root", type=Path, default=PROJECT.parent)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/qwen3vl_preflight/result.json")
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=401408)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
