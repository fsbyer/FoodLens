"""Compare legacy and OpenCLIP-official-preprocessed A3-CLIP runs on validation only."""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _read_history(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _repetition(captions):
    tokens = [WORD.findall(text.lower()) for text in captions]
    normalized = [" ".join(text.lower().split()) for text in captions]
    counts = Counter(normalized)
    n = len(captions)
    excess = sum(count - 1 for count in counts.values())
    repeated_samples = sum(counts[text] > 1 for text in normalized)
    bigram_excess = 0
    captions_with_repeat_bigram = 0
    adjacent_pairs = 0
    for row in tokens:
        adjacent_pairs += sum(left == right for left, right in zip(row, row[1:]))
        bigrams = Counter(zip(row, row[1:]))
        caption_excess = sum(count - 1 for count in bigrams.values() if count > 1)
        bigram_excess += caption_excess
        captions_with_repeat_bigram += caption_excess > 0
    lengths = [len(row) for row in tokens]
    total_words = sum(lengths)
    return {
        "samples": n,
        "unique_full_text_count_exact_normalized": len(counts),
        "samples_beyond_first_occurrence_of_full_text": excess,
        "fraction_samples_beyond_first_occurrence": excess / max(1, n),
        "samples_whose_caption_is_used_more_than_once": repeated_samples,
        "fraction_samples_whose_caption_is_used_more_than_once": repeated_samples / max(1, n),
        "captions_with_any_adjacent_repeated_word": sum(
            any(left == right for left, right in zip(row, row[1:])) for row in tokens),
        "adjacent_repeated_word_pairs_per_1000_tokens": 1000 * adjacent_pairs / max(1, total_words),
        "captions_with_repeated_bigram": captions_with_repeat_bigram,
        "repeated_bigram_excess_total": bigram_excess,
        "mean_word_tokens": statistics.mean(lengths) if lengths else 0.0,
        "median_word_tokens": statistics.median(lengths) if lengths else 0.0,
        "definition": "Full text lowercased and whitespace-collapsed. Excess=sample count minus unique count; repeated-caption samples count all samples whose normalized text appears at least twice. Words use regex [a-z0-9]+ optionally followed by apostrophe+s; repeated bigram excess counts occurrences beyond the first within each caption.",
    }


def _best(history_path, prediction_root):
    history = _read_history(history_path)
    best = max(history, key=lambda row: row["CIDEr-D"])
    pred_path = prediction_root / "predictions" / best["run_id"] / f"epoch_{best['epoch']:03d}" / "val_predictions.jsonl"
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    captions = [row["prediction"] for row in rows]
    result = {
        "best_epoch_by_validation_cider_d": best["epoch"],
        "epochs_completed": len(history),
        "best_epoch_metrics": {metric: best[metric] for metric in METRICS},
        "train_token_ce_at_best_epoch": best["train_token_ce"],
        "train_token_ce_first_epoch": history[0]["train_token_ce"],
        "train_token_ce_last_epoch": history[-1]["train_token_ce"],
        "last_epoch_cider_d": history[-1]["CIDEr-D"],
        "epoch_elapsed_seconds_sum": sum(float(row.get("epoch_seconds", 0.0)) for row in history),
        "peak_cuda_allocated_gb": max(float(row.get("gpu_peak_allocated_gb") or 0.0) for row in history),
        "peak_cuda_reserved_gb": max(float(row.get("gpu_peak_reserved_gb") or 0.0) for row in history),
        "prediction_path": str(pred_path.resolve()),
        "generation_diagnostics": _repetition(captions),
    }
    return result, history


def run():
    old, old_history = _best(PROJECT / "outputs/a3_clip_food500_8gb/history.jsonl",
                             PROJECT / "outputs/a3_clip_food500_8gb")
    new, new_history = _best(PROJECT / "outputs/a3_clip_food500_officialprep_8gb/history.jsonl",
                             PROJECT / "outputs/a3_clip_food500_officialprep_8gb")
    preflight_path = PROJECT / "outputs/a3_clip_food500_officialprep_8gb/preflight.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.exists() else None
    result = {
        "split": "validation",
        "validation_images": 993,
        "baseline": {"name": "A3-CLIP legacy shared preprocessing", "transform_profile": "shared", **old},
        "corrected": {"name": "A3-CLIP OpenCLIP official preprocessing", "transform_profile": "open_clip_vit_b16", **new},
        "comparison": {metric: new["best_epoch_metrics"][metric] - old["best_epoch_metrics"][metric]
                       for metric in METRICS},
        "preflight": preflight,
        "protocol": "Same fixed Food-500 Cap train/validation manifests, vocabulary, A3 decoder, seed and training schedule; checkpoint selected by validation CIDEr-D; both use greedy validation decoding. The sole intended change is replacing the legacy shared image transforms/input normalization path with the matching OpenCLIP ViT-B/16 OpenAI preprocessing profile.",
        "selection_caveat": "This is one controlled retraining, not a replicated seed study. Preprocessing includes crop/resize/interpolation/normalization differences, so the comparison estimates the bundled preprocessing correction rather than isolating each transform operation.",
    }
    out_dir = PROJECT / "outputs/a3_clip_officialprep_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    history_path = out_dir / "training_curve_comparison.csv"
    with history_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run", "epoch", "train_token_ce", *METRICS])
        writer.writeheader()
        for name, rows in (("legacy", old_history), ("official_preprocessing", new_history)):
            for row in rows:
                writer.writerow({"run": name, "epoch": row["epoch"], "train_token_ce": row["train_token_ce"],
                                 **{metric: row[metric] for metric in METRICS}})
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for name, rows, color in (("Legacy shared preprocessing", old_history, "#d97706"),
                                  ("OpenCLIP official preprocessing", new_history, "#2563eb")):
            epochs = [row["epoch"] for row in rows]
            axes[0].plot(epochs, [row["train_token_ce"] for row in rows], label=name, color=color)
            axes[1].plot(epochs, [row["CIDEr-D"] for row in rows], label=name, color=color)
        axes[0].set(title="Teacher-forced training loss", xlabel="Epoch", ylabel="Token CE")
        axes[1].set(title="Validation CIDEr-D", xlabel="Epoch", ylabel="CIDEr-D")
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "training_curves.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
