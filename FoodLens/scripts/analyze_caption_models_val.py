"""Compare frozen A1/A2/A3 checkpoints on one fixed stratified validation subset."""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.food500_cap import CaptionEvalDataset, collate_eval
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.caption_metrics import compute_caption_metrics
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary


MODEL_CHECKPOINTS = {
    "A1": PROJECT / "checkpoints/a1_food500/best.pt",
    "A2": PROJECT / "checkpoints/a2_food500_8gb/best.pt",
    "A3": PROJECT / "checkpoints/a3_food500_8gb/best.pt",
}
CONTENT_STOP = set("a an the and or but of to in on at for with from by is are was were be been being this that it as into over under topped served made".split())


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold())


def _phrase_present(phrase: str, tokens: list[str]) -> bool:
    wanted = _tokens(phrase.replace("_", " ").replace("-", " "))
    if not wanted:
        return False
    return any(tokens[index:index + len(wanted)] == wanted for index in range(len(tokens) - len(wanted) + 1))


def _lexical_row(prediction: str, references: list[str], category: str) -> dict:
    tokens = _tokens(prediction)
    content = [token for token in tokens if token not in CONTENT_STOP]
    counts = defaultdict(int)
    for token in content:
        counts[token] += 1
    repeated = sum(max(0, count - 1) for count in counts.values())
    reference_content = {token for reference in references for token in _tokens(reference)
                         if token not in CONTENT_STOP}
    overlap = len(set(content) & reference_content) / max(1, len(reference_content))
    return {"description_words": len(tokens),
            "repeated_content_word_rate": repeated / max(1, len(content)),
            "distinct_content_word_ratio": len(set(content)) / max(1, len(content)),
            "category_name_lexical_hit": _phrase_present(category, tokens),
            "reference_content_token_recall": overlap}


def _sample_items(val_records, images_dir: Path, sample_count: int, seed: int):
    grouped = CaptionEvalDataset(val_records, images_dir, transform=None).items
    by_category = defaultdict(list)
    for filename, captions in grouped:
        category = filename.replace("\\", "/").split("/")[0]
        by_category[category].append((filename, captions))
    rng = random.Random(seed)
    categories = sorted(by_category)
    chosen_categories = rng.sample(categories, min(sample_count, len(categories)))
    chosen = [rng.choice(by_category[category]) for category in chosen_categories]
    return sorted(chosen, key=lambda row: row[0])


def _average(rows, key):
    values = [float(row[key]) for row in rows]
    return sum(values) / max(1, len(values))


@torch.inference_mode()
def _evaluate_model(model_name, checkpoint_path, sample_items, device, batch_size):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary(checkpoint["vocab_tokens"])
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.eval()
    image_transform = build_transforms(int(config["data"]["image_size"]))[1]
    eval_dataset = CaptionEvalDataset([], config["paths"]["images_dir"], image_transform)
    eval_dataset.items = sample_items
    loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_eval, num_workers=0, pin_memory=device.type == "cuda")
    maximum_length = int(config["data"]["max_caption_length"])
    decoding = {"beam_size": 3, "length_penalty": 0.7}
    references, greedy_hypotheses, beam_hypotheses = {}, {}, {}
    prediction_rows = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for images, reference_list, filenames in loader:
        images = images.to(device, non_blocking=True)
        greedy_ids = model.generate_greedy(images, vocab.bos_id, vocab.eos_id, maximum_length)
        greedy_text = [vocab.decode(ids) for ids in greedy_ids]
        beam_text = []
        for index in range(images.shape[0]):
            beam_ids = model.generate_beam(
                images[index:index + 1], vocab.bos_id, vocab.eos_id,
                beam_size=decoding["beam_size"], max_length=maximum_length,
                length_penalty=decoding["length_penalty"])
            beam_text.append(vocab.decode(beam_ids))
        for filename, refs, greedy, beam in zip(filenames, reference_list, greedy_text, beam_text):
            references[filename] = refs
            greedy_hypotheses[filename] = greedy
            beam_hypotheses[filename] = beam
            category = filename.replace("\\", "/").split("/")[0]
            prediction_rows.append({"filename": filename, "category": category, "references": refs,
                                    "greedy": greedy, "beam": beam,
                                    "greedy_analysis": _lexical_row(greedy, refs, category),
                                    "beam_analysis": _lexical_row(beam, refs, category)})
    elapsed = time.perf_counter() - started
    scores = {"greedy": compute_caption_metrics(references, greedy_hypotheses),
              "beam": compute_caption_metrics(references, beam_hypotheses)}
    lexical = {}
    for decoder in ("greedy", "beam"):
        rows = [row[f"{decoder}_analysis"] for row in prediction_rows]
        lexical[decoder] = {
            "mean_description_words": _average(rows, "description_words"),
            "mean_repeated_content_word_rate": _average(rows, "repeated_content_word_rate"),
            "mean_distinct_content_word_ratio": _average(rows, "distinct_content_word_ratio"),
            "food_category_name_lexical_hit_rate": _average(rows, "category_name_lexical_hit"),
            "mean_reference_content_token_recall": _average(rows, "reference_content_token_recall"),
        }
    history_path = PROJECT / {"A1": "outputs/a1_food500/history.jsonl",
                              "A2": "outputs/a2_food500_8gb/history.jsonl",
                              "A3": "outputs/a3_food500_8gb/history.jsonl"}[model_name]
    history_rows = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
    best = max(history_rows, key=lambda row: row["CIDEr-D"])
    duration_values = [row.get("epoch_seconds") for row in history_rows if row.get("epoch_seconds") is not None]
    run_start = datetime.strptime(history_rows[0]["run_id"], "%Y%m%d_%H%M%S")
    last_checkpoint_path = checkpoint_path.with_name("last.pt")
    wall_clock_seconds = max(0.0, last_checkpoint_path.stat().st_mtime - run_start.timestamp())
    resource = {"parameters": sum(parameter.numel() for parameter in model.parameters()),
                "best_epoch": best["epoch"], "best_validation_metrics": {key: best[key] for key in
                    ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")},
                "training_epoch_seconds_sum": sum(duration_values) if duration_values else None,
                "training_wall_clock_approx_seconds": wall_clock_seconds,
                "training_peak_allocated_gb": max((row.get("gpu_peak_allocated_gb", 0) or 0)
                                                     for row in history_rows) or None,
                "training_peak_reserved_gb": max((row.get("gpu_peak_reserved_gb", 0) or 0)
                                                    for row in history_rows) or None,
                "analysis_inference_seconds": elapsed,
                "analysis_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9
                    if device.type == "cuda" else None,
                "subset_metrics": scores, "lexical_summary": lexical,
                "predictions": prediction_rows, "beam_config": decoding}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return resource


def run(args):
    checkpoint = torch.load(args.a1_checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    val_path = config["paths"]["processed_dir"] / "val.jsonl"
    val_records = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line]
    samples = _sample_items(val_records, config["paths"]["images_dir"], args.samples, args.seed)
    del checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {"split": "val", "seed": args.seed, "sample_count": len(samples),
              "sample_selection": "one image per category, seeded category/image selection",
              "sample_manifest": [{"filename": filename, "references": captions} for filename, captions in samples],
              "models": {}}
    for name, path in (("A1", args.a1_checkpoint), ("A2", args.a2_checkpoint), ("A3", args.a3_checkpoint)):
        result["models"][name] = _evaluate_model(name, path, samples, device, args.batch_size)
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for name, model_result in result["models"].items():
            for row in model_result["predictions"]:
                stream.write(json.dumps({"model": name, **row}, ensure_ascii=False) + "\n")
    print(json.dumps({"output_dir": str(output_dir), "sample_count": len(samples),
                      "models": {name: {"parameters": item["parameters"],
                                        "subset_cider_greedy": item["subset_metrics"]["greedy"]["CIDEr-D"],
                                        "subset_cider_beam": item["subset_metrics"]["beam"]["CIDEr-D"],
                                        "lexical_summary": item["lexical_summary"]}
                                 for name, item in result["models"].items()}}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a1-checkpoint", type=Path, default=MODEL_CHECKPOINTS["A1"])
    parser.add_argument("--a2-checkpoint", type=Path, default=MODEL_CHECKPOINTS["A2"])
    parser.add_argument("--a3-checkpoint", type=Path, default=MODEL_CHECKPOINTS["A3"])
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/caption_analysis_val"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
