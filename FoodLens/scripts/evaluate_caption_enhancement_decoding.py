"""Run the established six-setting decoding grid on A2-HR-320 and A3-FT only."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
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
    DECODERS, METRICS, _autocast, _beam_cached_batch, _decoded_length, _greedy_cached,
    _load_jsonl,
)


MODELS = {
    "A2-HR-320": ("A2", PROJECT / "checkpoints/a2_food500_hr320_8gb/best.pt"),
    "A3-FT": ("A3", PROJECT / "checkpoints/a3_food500_ft4_8gb/best.pt"),
}


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}
    reference_manifest = None

    for label, (architecture, checkpoint_path) in MODELS.items():
        checkpoint_path = checkpoint_path.resolve()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        vocab = Vocabulary(checkpoint["vocab_tokens"])
        model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        val_records = _load_jsonl(Path(config["paths"]["processed_dir"]) / "val.jsonl")
        _, transform = build_transforms(int(config["data"]["image_size"]))
        dataset = CaptionEvalDataset(val_records, config["paths"]["images_dir"], transform)
        manifest = {filename: refs for filename, refs in dataset.items}
        if reference_manifest is None:
            reference_manifest = manifest
        elif manifest != reference_manifest:
            raise ValueError(f"{label} validation manifest differs from the other enhancement model")
        if len(dataset) != args.expected_images:
            raise ValueError(f"Expected {args.expected_images} validation images, found {len(dataset)}")
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, collate_fn=collate_eval,
                            pin_memory=device.type == "cuda")
        max_length = int(config["data"]["max_caption_length"])
        training = config.get("training", {})
        amp_enabled = bool(training.get("amp", False) and device.type == "cuda")
        amp_dtype = torch.bfloat16 if training.get("amp_dtype") == "bfloat16" else torch.float16
        predictions = {row["name"]: {} for row in DECODERS}
        lengths = {row["name"]: [] for row in DECODERS}
        references = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()

        for images, ref_lists, filenames in tqdm(loader, desc=f"{label} validation decoding"):
            images = images.to(device, non_blocking=True)
            with _autocast(device, amp_enabled, amp_dtype):
                encoded = model.encode(images)
                visual = encoded[:3] if architecture == "A2" else (encoded[0],)
                for decoder in DECODERS:
                    if decoder["beam_size"] == 1:
                        sequences = _greedy_cached(model, architecture, visual, vocab, max_length)
                    else:
                        sequences = _beam_cached_batch(
                            model, architecture, visual, vocab,
                            decoder["beam_size"], max_length, decoder["length_penalty"])
                    for filename, refs, sequence in zip(filenames, ref_lists, sequences):
                        predictions[decoder["name"]][filename] = vocab.decode(sequence)
                        lengths[decoder["name"]].append(_decoded_length(sequence, vocab.eos_id))
                        references[filename] = refs

        wall_seconds = time.perf_counter() - started
        decoder_results = {}
        for decoder in DECODERS:
            key = decoder["name"]
            values = lengths[key]
            decoder_results[key] = {
                "decoder": decoder,
                "metrics": compute_caption_metrics(references, predictions[key]),
                "generation_length_tokens": {
                    "mean": statistics.mean(values), "median": statistics.median(values),
                    "min": min(values), "max": max(values),
                },
            }
        all_results[label] = {
            "architecture": architecture,
            "checkpoint": str(checkpoint_path),
            "images": len(dataset),
            "full_grid_wall_seconds_including_encoder": wall_seconds,
            "full_grid_captions_per_second": len(dataset) * len(DECODERS) / max(wall_seconds, 1e-9),
            "peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9
            if device.type == "cuda" else None,
            "results": decoder_results,
            "predictions": predictions,
            "references": references,
        }
        model.to("cpu")
        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "split": "validation", "num_images": args.expected_images,
        "protocol": "Existing six-setting A1/A2/A3 decoding grid, same fixed 993-image validation manifest; no test split.",
        "decoders": DECODERS, "metrics": list(METRICS),
        "models": {label: {key: value for key, value in result.items() if key not in ("predictions", "references")}
                   for label, result in all_results.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ["model", "decoder", "beam_size", "length_penalty", *METRICS,
               "length_mean", "length_median", "full_grid_wall_seconds", "peak_cuda_allocated_gb"]
    with (out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for label, model_result in all_results.items():
            for decoder_name, row in model_result["results"].items():
                length = row["generation_length_tokens"]
                writer.writerow({
                    "model": label, "decoder": decoder_name,
                    "beam_size": row["decoder"]["beam_size"],
                    "length_penalty": row["decoder"]["length_penalty"], **row["metrics"],
                    "length_mean": length["mean"], "length_median": length["median"],
                    "full_grid_wall_seconds": model_result["full_grid_wall_seconds_including_encoder"],
                    "peak_cuda_allocated_gb": model_result["peak_cuda_allocated_gb"],
                })
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for label, result in all_results.items():
            for decoder in DECODERS:
                key = decoder["name"]
                for filename in sorted(result["references"]):
                    stream.write(json.dumps({"model": label, "decoder": key, "filename": filename,
                                             "references": result["references"][filename],
                                             "prediction": result["predictions"][key][filename]},
                                            ensure_ascii=False) + "\n")
    print(json.dumps({label: {key: row["metrics"] for key, row in result["results"].items()}
                      for label, result in all_results.items()}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a2-hr-checkpoint", type=Path, default=MODELS["A2-HR-320"][1])
    parser.add_argument("--a3-ft-checkpoint", type=Path, default=MODELS["A3-FT"][1])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--expected-images", type=int, default=993)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/caption_enhancement_decoding")
    args = parser.parse_args()
    MODELS["A2-HR-320"] = ("A2", args.a2_hr_checkpoint)
    MODELS["A3-FT"] = ("A3", args.a3_ft_checkpoint)
    run(args)


if __name__ == "__main__":
    main()
