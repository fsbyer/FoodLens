"""Summarize fixed validation metrics, training cost, and matched caption examples."""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")
MODELS = {
    "A2-Base": ("outputs/a2_food500_8gb", 35_973_541),
    "A2-HR-320": ("outputs/a2_food500_hr320_8gb", 35_973_541),
    "A3-Base": ("outputs/a3_food500_8gb", 108_119_141),
    "A3-FT-4-blocks": ("outputs/a3_food500_ft4_8gb", 108_119_141),
    "A3-CLIP": ("outputs/a3_clip_food500_8gb", 108_119_909),
}


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def lexical_diagnostics(predictions):
    texts = [" ".join(row["prediction"].casefold().split()) for row in predictions.values()]
    tokenized = [re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text) for text in texts]
    lengths = [len(tokens) for tokens in tokenized]
    caption_counts = Counter(texts)
    repeated_unigram = sum(any(a == b for a, b in zip(tokens, tokens[1:])) for tokens in tokenized)
    repeated_bigram = 0
    repeated_bigram_excess = 0
    for tokens in tokenized:
        bigrams = list(zip(tokens, tokens[1:]))
        repeated_bigram += len(set(bigrams)) < len(bigrams)
        repeated_bigram_excess += len(bigrams) - len(set(bigrams))
    return {
        "samples": len(tokenized),
        "word_count_mean": statistics.mean(lengths) if lengths else 0.0,
        "word_count_median": statistics.median(lengths) if lengths else 0.0,
        "word_count_min": min(lengths, default=0),
        "word_count_max": max(lengths, default=0),
        "unique_full_caption_count": len(caption_counts),
        "samples_using_a_repeated_full_caption": sum(count for count in caption_counts.values() if count > 1),
        "most_common_full_captions": [{"caption": caption, "count": count}
                                       for caption, count in caption_counts.most_common(5)],
        "captions_with_adjacent_repeated_word": repeated_unigram,
        "captions_with_repeated_bigram": repeated_bigram,
        "repeated_bigram_excess_total": repeated_bigram_excess,
    }


def collect_model(name: str, output_rel: str, parameters: int):
    output = ROOT / output_rel
    history = read_jsonl(output / "history.jsonl")
    best = max(history, key=lambda row: row["CIDEr-D"])
    predictions_path = output / "predictions" / best["run_id"] / f"epoch_{int(best['epoch']):03d}" / "val_predictions.jsonl"
    predictions = {row["filename"]: row for row in read_jsonl(predictions_path)}
    duration = sum(float(row.get("epoch_seconds", 0.0)) for row in history)
    return {
        "name": name,
        "output_dir": output_rel,
        "parameters": parameters,
        "epochs_completed": len(history),
        "best_epoch": int(best["epoch"]),
        "best_validation_metrics": {key: best[key] for key in METRICS},
        "epoch_elapsed_seconds_sum": duration,
        "peak_allocated_gb": max(float(row.get("gpu_peak_allocated_gb") or 0.0) for row in history),
        "peak_reserved_gb": max(float(row.get("gpu_peak_reserved_gb") or 0.0) for row in history),
        "generation_diagnostics": lexical_diagnostics(predictions),
        "prediction_path": str(predictions_path.relative_to(ROOT)),
        "predictions": predictions,
    }


def main():
    case_file = ROOT / "outputs" / "caption_analysis_val" / "summary.json"
    sample_manifest = json.loads(case_file.read_text(encoding="utf-8"))["sample_manifest"]
    selected_samples = sample_manifest[:8]
    results = {}
    for name, (output, parameters) in MODELS.items():
        results[name] = collect_model(name, output, parameters)
    cases = []
    for sample in selected_samples:
        filename = sample["filename"]
        cases.append({
            "filename": filename,
            "references": sample["references"],
            "predictions": {name: model["predictions"][filename]["prediction"] for name, model in results.items()},
        })
    output_json = {
        "split": "validation",
        "sample_rule": "First eight images from the already fixed seed-20261201 stratified validation manifest; same samples for all models.",
        "model_summaries": {name: {key: value for key, value in model.items() if key != "predictions"}
                            for name, model in results.items()},
        "matched_caption_examples": cases,
    }
    out_dir = ROOT / "outputs" / "caption_enhancement_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(output_json, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Caption Enhancement Results", "", "Validation only; the fixed training/validation split, 4,965-token vocabulary, and caption evaluation protocol are shared. Best checkpoints are selected by validation CIDEr-D. Elapsed seconds sum per-epoch timers, which include training and validation but exclude startup/checkpoint writing.", "",
             "| Model | Best epoch | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr-D | Params (M) | Epoch seconds (train+val) | Peak alloc (GB) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, model in results.items():
        m = model["best_validation_metrics"]
        lines.append("| " + " | ".join([name, str(model["best_epoch"]), *(f"{m[key]:.4f}" for key in METRICS),
                                                 f"{model['parameters']/1e6:.2f}",
                                                 f"{model['epoch_elapsed_seconds_sum']:.1f}",
                                                 f"{model['peak_allocated_gb']:.3f}"]) + " |")
    lines.extend(["", "## Validation Generation Diagnostics", "",
                  "Word and repeated-bigram counts use a shared lowercase Unicode word tokenizer and are descriptive only.",
                  "Exact-caption duplicates are counted after whitespace normalization and lowercasing.",
                  "", "| Model | Mean / median words | Min–max | Unique full captions | Samples in repeated full captions | Adjacent repeated word | Captions with repeated bigram |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for name, model in results.items():
        d = model["generation_diagnostics"]
        lines.append(f"| {name} | {d['word_count_mean']:.2f} / {d['word_count_median']:.1f} | "
                     f"{d['word_count_min']}–{d['word_count_max']} | "
                     f"{d['unique_full_caption_count']} | {d['samples_using_a_repeated_full_caption']} | "
                     f"{d['captions_with_adjacent_repeated_word']} | "
                     f"{d['captions_with_repeated_bigram']} |")
    lines.extend(["", "## Matched Validation Caption Examples", ""])
    for sample in cases:
        lines.extend([f"### `{sample['filename']}`", "", f"Reference: {sample['references'][0]}", ""])
        lines.extend([f"- **{name}:** {prediction}" for name, prediction in sample["predictions"].items()])
        lines.append("")
    (out_dir / "caption_enhancement_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "models": list(results),
                      "best_epochs": {name: row["best_epoch"] for name, row in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
