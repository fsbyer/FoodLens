"""Validation-only A3-CLIP visual dependence test using an existing checkpoint."""
from __future__ import annotations

import argparse
import json
import random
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


def _autocast(device, enabled, dtype):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return torch.autocast(device_type="cpu", enabled=False)


@torch.inference_mode()
def _decode_greedy(model, memory, vocab, max_length):
    batch = memory.shape[0]
    prefix = torch.full((batch, 1), vocab.bos_id, dtype=torch.long, device=memory.device)
    finished = torch.zeros(batch, dtype=torch.bool, device=memory.device)
    sequences = [[] for _ in range(batch)]
    for _ in range(max_length):
        token = model.decode_prefix(memory, prefix)[:, -1].argmax(dim=-1)
        for index, token_id in enumerate(token.tolist()):
            if not finished[index]:
                sequences[index].append(token_id)
                if token_id == vocab.eos_id:
                    finished[index] = True
        if bool(finished.all()):
            break
        prefix = torch.cat((prefix, token[:, None]), dim=1)
    return [vocab.decode(sequence) for sequence in sequences]


def _repetition_stats(captions):
    """Adjacent-word rate uses word tokens; repeated-bigram excess counts duplicate occurrences."""
    token_lists = [re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()) for text in captions]
    total_tokens = sum(map(len, token_lists))
    adjacent = sum(sum(a == b for a, b in zip(tokens, tokens[1:])) for tokens in token_lists)
    repeated_bigram_excess = 0
    captions_with_repeated_bigram = 0
    for tokens in token_lists:
        bigrams = list(zip(tokens, tokens[1:]))
        counts = Counter(bigrams)
        excess = sum(count - 1 for count in counts.values() if count > 1)
        repeated_bigram_excess += excess
        captions_with_repeated_bigram += excess > 0
    exact = [" ".join(text.lower().split()) for text in captions]
    frequencies = Counter(exact)
    unique = len(frequencies)
    return {
        "samples": len(captions),
        "unique_full_text_count_exact_normalized": unique,
        "samples_beyond_first_occurrence_of_full_text": len(captions) - unique,
        "fraction_samples_beyond_first_occurrence": (len(captions) - unique) / max(1, len(captions)),
        "captions_with_any_adjacent_repeated_word": sum(
            any(a == b for a, b in zip(tokens, tokens[1:])) for tokens in token_lists),
        "adjacent_repeated_word_pairs_per_1000_tokens": 1000 * adjacent / max(1, total_tokens),
        "captions_with_repeated_bigram": captions_with_repeated_bigram,
        "repeated_bigram_excess_total": repeated_bigram_excess,
        "mean_word_tokens": statistics.mean(map(len, token_lists)) if token_lists else 0.0,
        "definition": "Full text is lowercased and whitespace-collapsed before exact uniqueness counting. Word tokens are regex [a-z0-9]+ optionally followed by apostrophe+s. Adjacent repeat rate counts identical consecutive word tokens per 1,000 tokens; repeated-bigram excess is occurrences beyond the first within each caption.",
    }


def _derangement(size, seed):
    indices = list(range(size))
    rng = random.Random(seed)
    for _ in range(1000):
        candidate = indices[:]
        rng.shuffle(candidate)
        if all(i != j for i, j in enumerate(candidate)):
            return candidate
    # Deterministic fallback is guaranteed to contain no fixed points.
    shift = max(1, size // 3)
    return [(i + shift) % size for i in range(size)]


@torch.inference_mode()
def run(args):
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary(checkpoint["vocab_tokens"])
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    records_path = Path(config["paths"]["processed_dir"]) / "val.jsonl"
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    _, transform = build_transforms(int(config["data"]["image_size"]),
                                    profile=str(config["data"].get("transform_profile", "shared")))
    dataset = CaptionEvalDataset(records, config["paths"]["images_dir"], transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_eval,
                        pin_memory=device.type == "cuda")
    filenames, references, memory_chunks = [], {}, []
    training = config.get("training", {})
    amp_enabled = bool(training.get("amp", False) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if training.get("amp_dtype") == "bfloat16" else torch.float16
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for images, refs, names in tqdm(loader, desc="Caching CLIP patch memories (validation only)"):
        images = images.to(device, non_blocking=True)
        with _autocast(device, amp_enabled, amp_dtype):
            memory, _ = model.encode(images)
        memory_chunks.append(memory.float().cpu())
        filenames.extend(names)
        references.update({name: ref for name, ref in zip(names, refs)})
    feature_cache_seconds = time.perf_counter() - started
    memory_bank = torch.cat(memory_chunks, dim=0)
    if len(memory_bank) != args.expected_images:
        raise ValueError(f"Expected {args.expected_images} images, got {len(memory_bank)}")

    n = len(filenames)
    permutation = _derangement(n, args.seed)
    mean_memory = memory_bank.mean(dim=0, keepdim=True)
    conditions = {
        "correct_image_features": lambda start, end: memory_bank[start:end],
        "deranged_other_image_features": lambda start, end: memory_bank[permutation[start:end]],
        "dataset_mean_patch_features": lambda start, end: mean_memory.expand(end - start, -1, -1),
    }
    results, captions_by_condition = {}, {}
    max_length = int(config["data"]["max_caption_length"])
    diagnostics_started = time.perf_counter()
    for name, selector in conditions.items():
        captions = []
        started_decode = time.perf_counter()
        for start in tqdm(range(0, n, args.batch_size), desc=f"Generating: {name}"):
            end = min(n, start + args.batch_size)
            memory = selector(start, end).to(device, non_blocking=True)
            with _autocast(device, amp_enabled, amp_dtype):
                captions.extend(_decode_greedy(model, memory, vocab, max_length))
        captions_by_condition[name] = captions
        predictions = dict(zip(filenames, captions))
        lengths = [len(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())) for text in captions]
        results[name] = {
            "caption_metrics": compute_caption_metrics(references, predictions),
            "generation_diagnostics": _repetition_stats(captions),
            "word_length_median": statistics.median(lengths),
            "wall_seconds": time.perf_counter() - started_decode,
        }

    baseline = captions_by_condition["correct_image_features"]
    change = {}
    for condition, captions in captions_by_condition.items():
        changed = [left != right for left, right in zip(baseline, captions)]
        change[condition] = {
            "captions_different_from_correct_count": sum(changed),
            "captions_different_from_correct_rate": sum(changed) / max(1, len(changed)),
        }

    norms = memory_bank.norm(dim=-1)
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    else:
        peak_gb = None
    report = {
        "checkpoint": str(checkpoint_path), "split": "validation",
        "num_images": n, "seed": args.seed,
        "visual_feature_shape_per_image": list(memory_bank.shape[1:]),
        "visual_feature_norm_mean": float(norms.mean()),
        "visual_feature_norm_std": float(norms.std(unbiased=False)),
        "feature_cache_wall_seconds": feature_cache_seconds,
        "diagnostic_total_seconds_including_generation": time.perf_counter() - diagnostics_started,
        "peak_cuda_allocated_gb": peak_gb,
        "condition_metrics": results,
        "caption_change_from_correct": change,
        "shuffle_protocol": "A seeded random derangement maps each validation example to a different validation image feature; captions/references stay aligned to the original image.",
        "mean_feature_protocol": "Each sample receives the spatial patchwise mean across all validation images; this is a diagnostic perturbation only, not a learned prior or model input in training.",
        "interpretation_scope": "Validation-only diagnostic using a fixed existing checkpoint; no optimization, training, test evaluation, or model selection.",
    }
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for index, filename in enumerate(filenames):
            stream.write(json.dumps({"filename": filename, "references": references[filename],
                                     **{condition: captions[index] for condition, captions in captions_by_condition.items()}},
                                    ensure_ascii=False) + "\n")
    with (out_dir / "paired_examples.jsonl").open("w", encoding="utf-8") as stream:
        for index in range(min(args.example_count, n)):
            stream.write(json.dumps({"filename": filenames[index], "references": references[filenames[index]],
                                     **{condition: captions[index] for condition, captions in captions_by_condition.items()}},
                                    ensure_ascii=False) + "\n")
    print(json.dumps({"output_dir": str(out_dir), "feature_shape": list(memory_bank.shape),
                      "condition_metrics": {key: value["caption_metrics"] for key, value in results.items()},
                      "generation_diagnostics": {key: value["generation_diagnostics"] for key, value in results.items()},
                      "caption_change_from_correct": change}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/a3_clip_food500_8gb/best.pt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--expected-images", type=int, default=993)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--example-count", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/a3_clip_diagnostics")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
