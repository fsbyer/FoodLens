"""Full-validation decoding comparison for frozen A1/A2/A3 checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import math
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
from foodlens.models.decoding import suppress_caption_special_tokens
from foodlens.tokenizer import Vocabulary


CHECKPOINTS = {
    "A1": PROJECT / "checkpoints/a1_food500/best.pt",
    "A2": PROJECT / "checkpoints/a2_food500_8gb/best.pt",
    "A3": PROJECT / "checkpoints/a3_food500_8gb/best.pt",
}
DECODERS = [
    {"name": "greedy", "beam_size": 1, "length_penalty": None},
    {"name": "beam2_lp07", "beam_size": 2, "length_penalty": 0.7},
    {"name": "beam3_lp00", "beam_size": 3, "length_penalty": 0.0},
    {"name": "beam3_lp07", "beam_size": 3, "length_penalty": 0.7},
    {"name": "beam3_lp10", "beam_size": 3, "length_penalty": 1.0},
    {"name": "beam5_lp07", "beam_size": 5, "length_penalty": 0.7},
]
METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")


def _load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _autocast(device, enabled, dtype):
    if device.type != "cuda" or not enabled:
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type="cuda", dtype=dtype)


def _rank(tokens, score, alpha):
    length = max(1, len(tokens) - 1)
    return score / (((5.0 + length) / 6.0) ** alpha)


@torch.inference_mode()
def _greedy_cached(model, model_name, visual, vocab, max_length):
    batch = visual[0].shape[0] if model_name == "A2" else visual[0].shape[0]
    device = visual[0].device
    if model_name == "A1":
        hidden = visual[0].unsqueeze(0)
        token = torch.full((batch, 1), vocab.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        sequences = [[] for _ in range(batch)]
        for _ in range(max_length):
            logits, hidden = model._step(token, hidden)
            logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
            token = logits.argmax(dim=-1, keepdim=True)
            for index, token_id in enumerate(token[:, 0].tolist()):
                if not finished[index]:
                    sequences[index].append(token_id)
                    if token_id == vocab.eos_id:
                        finished[index] = True
            if finished.all():
                break
        return sequences
    if model_name == "A2":
        features, keys, hidden = visual
        token = torch.full((batch,), vocab.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        sequences = [[] for _ in range(batch)]
        for _ in range(max_length):
            logits, hidden, _ = model._step(token, hidden, features, keys)
            logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
            token = logits.argmax(dim=-1)
            for index, token_id in enumerate(token.tolist()):
                if not finished[index]:
                    sequences[index].append(token_id)
                    if token_id == vocab.eos_id:
                        finished[index] = True
            if finished.all():
                break
        return sequences
    memory = visual[0]
    prefix = torch.full((batch, 1), vocab.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    sequences = [[] for _ in range(batch)]
    for _ in range(max_length):
        logits = model.decode_prefix(memory, prefix)[:, -1]
        logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
        token = logits.argmax(dim=-1)
        for index, token_id in enumerate(token.tolist()):
            if not finished[index]:
                sequences[index].append(token_id)
                if token_id == vocab.eos_id:
                    finished[index] = True
        if finished.all():
            break
        prefix = torch.cat((prefix, token[:, None]), dim=1)
    return sequences


@torch.inference_mode()
def _beam_cached(model, model_name, visual, index, vocab, beam_size, max_length, alpha):
    if model_name == "A1":
        hidden = visual[0][index:index + 1].unsqueeze(0)
        beams = [([vocab.bos_id], 0.0, hidden, False)]
        for _ in range(max_length):
            candidates = []
            for tokens, score, state, ended in beams:
                if ended:
                    candidates.append((tokens, score, state, True))
                    continue
                token = torch.tensor([[tokens[-1]]], device=hidden.device)
                logits, next_state = model._step(token, state)
                logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
                log_probs = torch.log_softmax(logits[0], dim=-1)
                values, ids = torch.topk(log_probs, k=min(beam_size, log_probs.numel()))
                for value, token_id in zip(values.tolist(), ids.tolist()):
                    candidates.append((tokens + [token_id], score + value, next_state,
                                       token_id == vocab.eos_id))
            beams = sorted(candidates, key=lambda item: _rank(item[0], item[1], alpha), reverse=True)[:beam_size]
            if all(item[3] for item in beams):
                break
        return max(beams, key=lambda item: _rank(item[0], item[1], alpha))[0][1:][:max_length]
    if model_name == "A2":
        features, keys, initial = visual
        features, keys, hidden = features[index:index + 1], keys[index:index + 1], initial[index:index + 1]
        beams = [([vocab.bos_id], 0.0, hidden, False)]
        for _ in range(max_length):
            candidates = []
            for tokens, score, state, ended in beams:
                if ended:
                    candidates.append((tokens, score, state, True))
                    continue
                token = torch.tensor([tokens[-1]], device=hidden.device)
                logits, next_state, _ = model._step(token, state, features, keys)
                logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
                log_probs = torch.log_softmax(logits[0], dim=-1)
                values, ids = torch.topk(log_probs, k=min(beam_size, log_probs.numel()))
                for value, token_id in zip(values.tolist(), ids.tolist()):
                    candidates.append((tokens + [token_id], score + value, next_state,
                                       token_id == vocab.eos_id))
            beams = sorted(candidates, key=lambda item: _rank(item[0], item[1], alpha), reverse=True)[:beam_size]
            if all(item[3] for item in beams):
                break
        return max(beams, key=lambda item: _rank(item[0], item[1], alpha))[0][1:][:max_length]
    memory = visual[0][index:index + 1]
    beams = [([vocab.bos_id], 0.0, False)]
    for _ in range(max_length):
        candidates = []
        for tokens, score, ended in beams:
            if ended:
                candidates.append((tokens, score, True))
                continue
            prefix = torch.tensor([tokens], dtype=torch.long, device=memory.device)
            logits = model.decode_prefix(memory, prefix)[0, -1]
            logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
            log_probs = torch.log_softmax(logits, dim=-1)
            values, ids = torch.topk(log_probs, k=min(beam_size, log_probs.numel()))
            for value, token_id in zip(values.tolist(), ids.tolist()):
                candidates.append((tokens + [token_id], score + value, token_id == vocab.eos_id))
        beams = sorted(candidates, key=lambda item: _rank(item[0], item[1], alpha), reverse=True)[:beam_size]
        if all(item[2] for item in beams):
            break
    return max(beams, key=lambda item: _rank(item[0], item[1], alpha))[0][1:][:max_length]


@torch.inference_mode()
def _beam_cached_batch(model, model_name, visual, vocab, beam_size, max_length, alpha):
    """Vectorize beam states across a small image batch, sharing the visual encoding."""
    if model_name == "A1":
        initial = visual[0]
        batch, device = initial.shape[0], initial.device
        states = initial[:, None, :].expand(-1, beam_size, -1).contiguous()
        states[:, 1:] = 0
    elif model_name == "A2":
        features, keys, initial = visual
        batch, device = initial.shape[0], initial.device
        states = initial[:, None, :].expand(-1, beam_size, -1).contiguous()
        states[:, 1:] = 0
        feature_batch = features[:, None].expand(-1, beam_size, -1, -1).reshape(
            batch * beam_size, features.shape[1], features.shape[2])
        key_batch = keys[:, None].expand_as(features[:, None].expand(-1, beam_size, -1, -1)).reshape_as(feature_batch)
    else:
        memory = visual[0]
        batch, device = memory.shape[0], memory.device
        memory_batch = memory[:, None].expand(-1, beam_size, -1, -1).reshape(
            batch * beam_size, memory.shape[1], memory.shape[2])

    tokens = torch.full((batch, beam_size, max_length + 1), vocab.pad_id,
                        dtype=torch.long, device=device)
    tokens[:, :, 0] = vocab.bos_id
    lengths = torch.ones((batch, beam_size), dtype=torch.long, device=device)
    scores = torch.full((batch, beam_size), float("-inf"), device=device)
    scores[:, 0] = 0.0
    ended = torch.zeros((batch, beam_size), dtype=torch.bool, device=device)
    batch_indices = torch.arange(batch, device=device)[:, None]

    for step in range(max_length):
        token_positions = (lengths - 1).clamp(min=0)
        last_tokens = tokens.gather(2, token_positions[:, :, None]).reshape(batch * beam_size)
        if model_name == "A1":
            logits, next_states = model._step(last_tokens[:, None], states.reshape(1, batch * beam_size, -1))
            logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
            log_probs = torch.log_softmax(logits, dim=-1).reshape(batch, beam_size, -1)
            next_states = next_states.reshape(1, batch, beam_size, -1).squeeze(0)
        elif model_name == "A2":
            logits, next_states, _ = model._step(last_tokens, states.reshape(batch * beam_size, -1),
                                                  feature_batch, key_batch)
            logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
            log_probs = torch.log_softmax(logits, dim=-1).reshape(batch, beam_size, -1)
            next_states = next_states.reshape(batch, beam_size, -1)
        else:
            prefix = tokens[:, :, :step + 1].reshape(batch * beam_size, step + 1)
            logits = model.decode_prefix(memory_batch, prefix)[:, -1]
            logits = suppress_caption_special_tokens(logits, vocab.pad_id, vocab.bos_id)
            log_probs = torch.log_softmax(logits, dim=-1).reshape(batch, beam_size, -1)

        log_probs = log_probs.masked_fill(ended[:, :, None], float("-inf"))
        log_probs[:, :, vocab.eos_id] = torch.where(ended, 0.0, log_probs[:, :, vocab.eos_id])
        candidate_scores = scores[:, :, None] + log_probs
        candidate_lengths = lengths[:, :, None] + (~ended[:, :, None]).long()
        norm = ((5.0 + (candidate_lengths - 1).clamp(min=1).float()) / 6.0) ** alpha
        ranked = candidate_scores / norm
        selected_rank, flat_indices = ranked.flatten(1).topk(beam_size, dim=1)
        del selected_rank
        vocab_size = log_probs.shape[-1]
        parent = torch.div(flat_indices, vocab_size, rounding_mode="floor")
        next_token = flat_indices % vocab_size
        parent_scores = scores.gather(1, parent)
        parent_ended = ended.gather(1, parent)
        parent_lengths = lengths.gather(1, parent)
        parent_tokens = tokens.gather(1, parent[:, :, None].expand(-1, -1, max_length + 1))
        active = ~parent_ended
        parent_tokens[batch_indices.expand_as(parent),
                      torch.arange(beam_size, device=device)[None, :].expand(batch, -1),
                      parent_lengths] = torch.where(active, next_token, vocab.pad_id)
        lengths = parent_lengths + active.long()
        tokens = parent_tokens
        scores = parent_scores + torch.where(parent_ended, 0.0,
                                               log_probs.gather(1, parent[:, :, None].expand(-1, -1, vocab_size))
                                               .gather(2, next_token[:, :, None]).squeeze(-1))
        ended = parent_ended | (next_token == vocab.eos_id)
        if model_name != "A3":
            states = next_states.gather(1, parent[:, :, None].expand(-1, -1, next_states.shape[-1]))
        if bool(ended.all()):
            break

    final_length = (lengths - 1).clamp(min=1).float()
    final_scores = scores / (((5.0 + final_length) / 6.0) ** alpha)
    best = final_scores.argmax(dim=1)
    results = []
    for row in range(batch):
        index = int(best[row])
        size = int(lengths[row, index])
        results.append(tokens[row, index, 1:size].tolist()[:max_length])
    return results


def _decoded_length(ids, eos_id):
    count = 0
    for token_id in ids:
        if token_id == eos_id:
            break
        count += 1
    return count


def _quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    x = (len(ordered) - 1) * q
    lo, hi = math.floor(x), math.ceil(x)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - x) + ordered[hi] * (x - lo)


def _load_model(name, path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary(checkpoint["vocab_tokens"])
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return checkpoint, config, vocab, model


@torch.inference_mode()
def run(args):
    paths = {name: path.resolve() for name, path in
             (("A1", args.a1_checkpoint), ("A2", args.a2_checkpoint), ("A3", args.a3_checkpoint))}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configs = {}
    manifests = {}
    for name, path in paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        configs[name] = config
        val_path = Path(config["paths"]["processed_dir"]) / "val.jsonl"
        records = _load_jsonl(val_path)
        manifest = CaptionEvalDataset(records, config["paths"]["images_dir"], None).items
        manifests[name] = {filename: refs for filename, refs in manifest}
        del checkpoint
    filenames = sorted(manifests["A1"])
    for name in ("A2", "A3"):
        if manifests[name] != manifests["A1"]:
            raise ValueError(f"{name} validation manifest differs from A1; refusing non-identical comparison")
    if len(filenames) != args.expected_images:
        raise ValueError(f"Expected {args.expected_images} validation images, found {len(filenames)}")

    model_results = {}
    for name, path in paths.items():
        checkpoint, config, vocab, model = _load_model(name, path, device)
        _, transform = build_transforms(int(config["data"]["image_size"]))
        dataset = CaptionEvalDataset(_load_jsonl(Path(config["paths"]["processed_dir"]) / "val.jsonl"),
                                     config["paths"]["images_dir"], transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            collate_fn=collate_eval, pin_memory=device.type == "cuda")
        max_length = int(config["data"]["max_caption_length"])
        train_cfg = config.get("training", {})
        amp_enabled = bool(train_cfg.get("amp", False) and device.type == "cuda")
        amp_dtype = torch.bfloat16 if train_cfg.get("amp_dtype") == "bfloat16" else torch.float16
        predictions = {row["name"]: {} for row in DECODERS}
        lengths = {row["name"]: [] for row in DECODERS}
        references = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for images, reference_lists, batch_filenames in tqdm(loader, desc=f"{name} cached val decoding"):
            images = images.to(device, non_blocking=True)
            with _autocast(device, amp_enabled, amp_dtype):
                visual_raw = model.encode(images)
                if name == "A1":
                    visual = (visual_raw,)
                elif name == "A2":
                    visual = visual_raw[:3]
                else:
                    visual = (visual_raw[0],)
                for decoder in DECODERS:
                    if decoder["beam_size"] == 1:
                        sequences = _greedy_cached(model, name, visual, vocab, max_length)
                    else:
                        sequences = _beam_cached_batch(model, name, visual, vocab,
                                                       decoder["beam_size"], max_length,
                                                       decoder["length_penalty"])
                    for filename, refs, sequence in zip(batch_filenames, reference_lists, sequences):
                        text = vocab.decode(sequence)
                        predictions[decoder["name"]][filename] = text
                        lengths[decoder["name"]].append(_decoded_length(sequence, vocab.eos_id))
                        references[filename] = refs
        decode_seconds = time.perf_counter() - started
        results = {}
        for decoder in DECODERS:
            name_key = decoder["name"]
            scores = compute_caption_metrics(references, predictions[name_key])
            values = lengths[name_key]
            results[name_key] = {"decoder": decoder, "metrics": scores,
                                 "generation_length_tokens": {"mean": statistics.mean(values),
                                                               "median": statistics.median(values),
                                                               "p90": _quantile(values, 0.9),
                                                               "min": min(values), "max": max(values)}}
        model_results[name] = {"checkpoint": str(paths[name]), "images": len(filenames),
                               "full_grid_wall_seconds_including_encoder": decode_seconds,
                               "full_grid_captions_per_second": len(filenames) * len(DECODERS) /
                                                                max(1e-9, decode_seconds),
                               "peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9
                                   if device.type == "cuda" else None,
                               "results": results, "predictions": predictions,
                               "references": references}
        model.to("cpu")
        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    compact = {"split": "val", "num_images": len(filenames),
               "sample_ids": filenames, "protocol": "same fixed validation manifest; no test split",
               "decoders": DECODERS, "metrics": list(METRICS),
               "models": {name: {"checkpoint": item["checkpoint"], "images": item["images"],
                                 "full_grid_wall_seconds_including_encoder": item["full_grid_wall_seconds_including_encoder"],
                                 "full_grid_captions_per_second": item["full_grid_captions_per_second"],
                                 "peak_cuda_allocated_gb": item["peak_cuda_allocated_gb"],
                                 "results": item["results"]}
                          for name, item in model_results.items()}}
    (out_dir / "summary.json").write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    metric_columns = ["model", "decoder", "beam_size", "length_penalty", *METRICS,
                      "length_mean", "length_median", "length_p90", "full_grid_wall_seconds",
                      "peak_cuda_allocated_gb"]
    with (out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=metric_columns)
        writer.writeheader()
        for model_name, item in compact["models"].items():
            for decoder_name, row in item["results"].items():
                length = row["generation_length_tokens"]
                writer.writerow({"model": model_name, "decoder": decoder_name,
                                 "beam_size": row["decoder"]["beam_size"],
                                 "length_penalty": row["decoder"]["length_penalty"],
                                 **row["metrics"], "length_mean": length["mean"],
                                 "length_median": length["median"], "length_p90": length["p90"],
                                 "full_grid_wall_seconds": item["full_grid_wall_seconds_including_encoder"],
                                 "peak_cuda_allocated_gb": item["peak_cuda_allocated_gb"]})
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for model_name, item in model_results.items():
            for decoder in DECODERS:
                key = decoder["name"]
                for filename in filenames:
                    stream.write(json.dumps({"model": model_name, "decoder": key,
                                             "filename": filename,
                                             "references": item["references"][filename],
                                             "prediction": item["predictions"][key][filename]},
                                            ensure_ascii=False) + "\n")
    print(json.dumps({"output_dir": str(out_dir), "num_images": len(filenames),
                      "models": {model_name: {key: {metric: row["metrics"][metric]
                                                   for metric in METRICS}
                                              for key, row in item["results"].items()}
                                  for model_name, item in model_results.items()}},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a1-checkpoint", type=Path, default=CHECKPOINTS["A1"])
    parser.add_argument("--a2-checkpoint", type=Path, default=CHECKPOINTS["A2"])
    parser.add_argument("--a3-checkpoint", type=Path, default=CHECKPOINTS["A3"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--expected-images", type=int, default=993)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/caption_decoding_grid_val")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
