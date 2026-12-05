"""Evaluate the predeclared eight Food-500 Cap captioning groups on val or test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.food500_cap import CaptionEvalDataset, collate_eval
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.caption_metrics import compute_caption_metrics
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary
from scripts.evaluate_caption_decoding_grid import (
    _autocast, _beam_cached_batch, _decoded_length, _greedy_cached, _load_jsonl,
)


METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")


def _tokenize_for_diagnostics(text: str) -> list[str]:
    return re.findall(r"[\w]+(?:['’][\w]+)*", text.casefold(), flags=re.UNICODE)


def _caption_diagnostics(predictions: dict[str, str], lengths: list[int], *, include_category_hit: bool):
    normalized = [re.sub(r"\s+", " ", text.casefold()).strip() for text in predictions.values()]
    adjacent_repeats = repeated_bigrams = bigram_excess = 0
    category_hits = 0
    for filename, caption in predictions.items():
        words = _tokenize_for_diagnostics(caption)
        adjacent_repeats += int(any(left == right for left, right in zip(words, words[1:])))
        counts = Counter(zip(words, words[1:]))
        repeated_bigrams += int(any(count > 1 for count in counts.values()))
        bigram_excess += sum(count - 1 for count in counts.values() if count > 1)
        if include_category_hit:
            category = Path(filename).parent.name
            category_words = _tokenize_for_diagnostics(category.replace("_", " ").replace("-", " "))
            hit = any(words[index:index + len(category_words)] == category_words
                      for index in range(max(0, len(words) - len(category_words) + 1)))
            category_hits += int(hit)
    values = list(predictions.values())
    result = {
        "generation_length_tokens": {"mean": statistics.mean(lengths), "median": statistics.median(lengths),
                                     "min": min(lengths), "max": max(lengths)},
        "unique_full_captions_casefold_whitespace_normalized": len(set(normalized)),
        "samples_reusing_a_full_caption": len(normalized) - len(set(normalized)),
        "captions_with_adjacent_repeated_word": adjacent_repeats,
        "captions_with_repeated_bigram": repeated_bigrams,
        "repeated_bigram_excess_total": bigram_excess,
    }
    if include_category_hit:
        result["approx_category_phrase_hit"] = {
            "count": category_hits, "rate": category_hits / max(1, len(values)),
            "definition": "Exact contiguous token phrase from the image's parent-folder category after case-folding and splitting underscore/hyphen; a rough lexical hit only, not semantic food recognition.",
        }
    return result


def _vocab_hash(tokens):
    value = json.dumps(tokens, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def run(args):
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("Refusing to read the formal test split without --confirm-test.")
    cfg_path = args.config.resolve()
    frozen = json.loads(cfg_path.read_text(encoding="utf-8"))
    dataset_cfg = frozen["dataset"]
    processed_dir = (PROJECT / dataset_cfg["processed_dir"]).resolve()
    checkpoint_image_root = (PROJECT / dataset_cfg["image_root"]).resolve()
    image_root_key = "test_image_root" if args.split == "test" else "image_root"
    image_root = (PROJECT / dataset_cfg.get(image_root_key, dataset_cfg["image_root"])).resolve()
    manifest_path = (processed_dir / dataset_cfg["manifests"][args.split]).resolve()
    records = _load_jsonl(manifest_path)
    manifest_image_count = len({row["filename"] for row in records})
    excluded_missing_images = []
    if args.split == "test":
        excluded_missing_images = sorted({
            row["filename"] for row in records
            if not (image_root / Path(*row["filename"].replace("\\", "/").split("/"))).is_file()
        })
        if len(excluded_missing_images) != 2:
            raise RuntimeError(
                f"Expected the two previously recorded unavailable test images, found "
                f"{len(excluded_missing_images)} under {image_root}: {excluded_missing_images}"
            )
        excluded_set = set(excluded_missing_images)
        records = [row for row in records if row["filename"] not in excluded_set]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = args.output_dir.resolve() if args.output_dir else PROJECT / f"outputs/final_acceptance_{args.split}"
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is non-empty: {output_dir}; choose a new path or pass --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_results = {}
    shared_manifest = None
    shared_vocab_hash = None
    all_predictions = []
    for group in frozen["models"]:
        checkpoint_path = (PROJECT / group["checkpoint"]).resolve()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        vocab_tokens = checkpoint["vocab_tokens"]
        vocab = Vocabulary(vocab_tokens)
        vocab_hash = _vocab_hash(vocab_tokens)
        if shared_vocab_hash is None:
            shared_vocab_hash = vocab_hash
        elif vocab_hash != shared_vocab_hash:
            raise ValueError(f"Vocabulary mismatch for {group['name']}")
        if config["model"].get("name", "a1_cnn_gru") != {
                "A1": "a1_cnn_gru", "A2": "a2_cnn_grid_attention_gru",
                "A3": "a3_vit_transformer"}[group["architecture"]]:
            raise ValueError(f"Checkpoint architecture mismatch for {group['name']}")
        ckpt_processed = Path(config["paths"]["processed_dir"]).resolve()
        ckpt_images = Path(config["paths"]["images_dir"]).resolve()
        if ckpt_processed != processed_dir or ckpt_images != checkpoint_image_root:
            raise ValueError(f"Dataset path mismatch in checkpoint for {group['name']}")
        _, transform = build_transforms(int(config["data"]["image_size"]),
                                        str(config["data"].get("transform_profile", "shared")))
        dataset = CaptionEvalDataset(records, image_root, transform)
        current_manifest = dataset.items
        if shared_manifest is None:
            shared_manifest = current_manifest
        elif current_manifest != shared_manifest:
            raise ValueError(f"Image/reference manifest mismatch for {group['name']}")
        model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=collate_eval,
                            pin_memory=device.type == "cuda")
        max_length = int(config["data"].get("max_caption_length", frozen["max_caption_length"]))
        training = config.get("training", {})
        amp_enabled = bool(training.get("amp", False) and device.type == "cuda")
        amp_dtype = torch.bfloat16 if training.get("amp_dtype") == "bfloat16" else torch.float16
        predictions, references, lengths = {}, {}, []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        architecture = group["architecture"]
        for images, ref_lists, filenames in tqdm(loader, desc=f"{args.split}: {group['name']}"):
            images = images.to(device, non_blocking=True)
            with _autocast(device, amp_enabled, amp_dtype):
                encoded = model.encode(images)
                if architecture == "A1":
                    visual = (encoded,)
                elif architecture == "A2":
                    visual = encoded[:3]
                else:
                    visual = (encoded[0],)
                if group["decoder"] == "greedy":
                    sequences = _greedy_cached(model, architecture, visual, vocab, max_length)
                elif group["decoder"] == "beam":
                    sequences = _beam_cached_batch(model, architecture, visual, vocab,
                                                   int(group["beam_size"]), max_length,
                                                   float(group["length_penalty"]))
                else:
                    raise ValueError(f"Unknown decoder: {group['decoder']}")
            for filename, refs, sequence in zip(filenames, ref_lists, sequences):
                predictions[filename] = vocab.decode(sequence)
                references[filename] = refs
                lengths.append(_decoded_length(sequence, vocab.eos_id))
        inference_seconds = time.perf_counter() - started
        metrics = compute_caption_metrics(references, predictions)
        diagnostics = _caption_diagnostics(predictions, lengths, include_category_hit=args.split == "val")
        model_results[group["name"]] = {
            "checkpoint": str(checkpoint_path), "checkpoint_size_bytes": checkpoint_path.stat().st_size,
            "checkpoint_epoch_field": checkpoint.get("epoch"),
            "checkpoint_config": _json_safe(config),
            "architecture": architecture, "image_size": int(config["data"]["image_size"]),
            "max_caption_length": max_length, "vocab_size": len(vocab.itos),
            "vocab_sha256": vocab_hash, "decoder": group,
            "n_images": len(predictions), "metrics": metrics, "diagnostics": diagnostics,
            "inference_wall_seconds": inference_seconds,
            "seconds_per_image": inference_seconds / max(1, len(predictions)),
            "peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9
                if device.type == "cuda" else None,
        }
        for filename in sorted(references):
            all_predictions.append({"model": group["name"], "filename": filename,
                                    "references": references[filename],
                                    "prediction": predictions[filename]})
        model.to("cpu")
        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

    protocol = {
        "split": args.split, "manifest": str(manifest_path), "image_root": str(image_root),
        "n_manifest_images": manifest_image_count, "excluded_missing_images": excluded_missing_images,
        "n_images": len(shared_manifest or []),
        "metrics": list(METRICS), "scorer": "COCO-caption PTBTokenizer + BLEU(1..4), METEOR, ROUGE-L, CIDEr-D",
        "beam_length_penalty": "GNMT ((5 + generated_length) / 6)^alpha; generated length excludes BOS and includes EOS",
        "special_token_policy": "PAD and BOS logits are masked to negative infinity during greedy, beam, and sampling generation; EOS terminates decoding and is omitted by the vocabulary decoder",
        "shared_vocab_sha256": shared_vocab_hash,
        "same_manifest_and_references_for_all_models": True,
        "compute_device": str(device),
        "test_confirmation_flag": bool(args.confirm_test) if args.split == "test" else None,
    }
    (output_dir / "summary.json").write_text(json.dumps({"protocol": protocol, "models": model_results},
                                                         ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        columns = ["model", "decoder", "beam_size", "length_penalty", *METRICS,
                   "length_mean", "length_median", "inference_wall_seconds", "seconds_per_image",
                   "peak_cuda_allocated_gb", "approx_category_phrase_hit_rate"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name, item in model_results.items():
            diag, decoder = item["diagnostics"], item["decoder"]
            writer.writerow({"model": name, "decoder": decoder["decoder"],
                             "beam_size": decoder["beam_size"], "length_penalty": decoder["length_penalty"],
                             **item["metrics"], "length_mean": diag["generation_length_tokens"]["mean"],
                             "length_median": diag["generation_length_tokens"]["median"],
                             "inference_wall_seconds": item["inference_wall_seconds"],
                             "seconds_per_image": item["seconds_per_image"],
                             "peak_cuda_allocated_gb": item["peak_cuda_allocated_gb"],
                             "approx_category_phrase_hit_rate": diag.get("approx_category_phrase_hit", {}).get("rate")})
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in all_predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"output_dir": str(output_dir), "split": args.split,
                      "n_images": len(shared_manifest or []), "device": str(device),
                      "models": {name: {"metrics": value["metrics"],
                                        "diagnostics": value["diagnostics"],
                                        "inference_seconds": value["inference_wall_seconds"]}
                                 for name, value in model_results.items()}},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/captioning_final_test.json")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confirm-test", action="store_true",
                        help="Required acknowledgement before reading test.jsonl; this does not tune models.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
