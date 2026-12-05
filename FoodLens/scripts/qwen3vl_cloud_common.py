"""Cloud-side Qwen3-VL loading, prompting and uniform structured evaluation."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from foodlens.evaluation.nutrition_metrics import strict_json_loads

PROJECT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_processor(model_id=MODEL_ID, *, min_pixels=200_704, max_pixels=401_408, local_files_only=False):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    # Qwen3-VL's official processor API expresses the image pixel budget via edge bounds.
    processor.image_processor.size = {"longest_edge": int(max_pixels),
                                      "shortest_edge": int(min_pixels)}
    return processor


def load_model(model_id=MODEL_ID, *, quantized=False, adapter=None, local_files_only=False):
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-VL cloud scripts require a CUDA GPU; they are not intended for local execution.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = {"torch_dtype": dtype, "device_map": "auto", "attn_implementation": "sdpa",
              "local_files_only": local_files_only}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=local_files_only)
    model.eval()
    return model, dtype


def conversation(image: Image.Image, prompt: str, answer: str | None = None):
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": prompt}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def image_path(image_root: Path, relative: str) -> Path:
    return image_root.joinpath(*relative.replace("\\", "/").split("/"))


def input_tensors(processor, image: Image.Image, prompt: str, *, answer=None):
    full = processor.apply_chat_template(conversation(image, prompt, answer), tokenize=True,
                                         add_generation_prompt=False if answer is not None else True,
                                         return_dict=True, return_tensors="pt")
    full.pop("token_type_ids", None)
    if answer is None:
        return full, full["input_ids"].shape[1]
    prompt_only = processor.apply_chat_template(conversation(image, prompt), tokenize=True,
                                                add_generation_prompt=True, return_dict=True,
                                                return_tensors="pt")
    prefix_length = int(prompt_only["input_ids"].shape[1])
    return full, prefix_length


def _parse(raw):
    try:
        return strict_json_loads(raw.strip())
    except (json.JSONDecodeError, TypeError, AttributeError, ValueError):
        return None


@torch.inference_mode()
def evaluate_rows(model, processor, rows, image_root: Path, output_dir: Path, *, max_new_tokens=256,
                  predictions_only=False):
    if not predictions_only:
        from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
        from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics

    model.eval()
    predictions, parsed_predictions, targets, raw_texts = [], [], [], []
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = max(1, int(os.environ.get("QWEN_EVAL_BATCH_SIZE", "4")))
    old_padding_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"

    try:
        with tqdm(total=len(rows), desc=f"Evaluating (bs={batch_size})",
                  unit="image") as progress:
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                conversations = []

                for row in batch:
                    with Image.open(image_path(image_root, row["image"])) as source:
                        image = source.convert("RGB")
                    conversations.append(conversation(image, row["prompt"]))

                inputs = processor.apply_chat_template(
                    conversations,
                    tokenize=True,
                    add_generation_prompt=True,
                    padding=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                inputs.pop("token_type_ids", None)
                prompt_length = inputs["input_ids"].shape[1]

                inputs = {
                    key: value.to(model.device)
                    if isinstance(value, torch.Tensor) else value
                    for key, value in inputs.items()
                }

                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=max_new_tokens,
                )

                decoded = processor.batch_decode(
                    generated[:, prompt_length:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )

                assert len(decoded) == len(batch)

                for row, raw in zip(batch, decoded):
                    parsed = _parse(raw)
                    prediction_row = {
                        "dish_id": row["dish_id"],
                        "image": row["image"],
                        "raw_text": raw,
                        "prediction": parsed,
                    }
                    if not predictions_only:
                        target = json.loads(row["target_json"])
                        prediction_row["target"] = target
                        targets.append({"dish_id": row["dish_id"], "target": target})
                    predictions.append(prediction_row)
                    parsed_predictions.append(parsed)
                    raw_texts.append(raw)

                progress.update(len(batch))
    finally:
        processor.tokenizer.padding_side = old_padding_side

    metrics = None
    if not predictions_only:
        metrics = evaluate_nutrition_predictions(parsed_predictions, targets)
        metrics.update(compute_structured_text_metrics(parsed_predictions, targets, raw_texts))
        (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return metrics, predictions
