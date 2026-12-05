"""Compare vectorized cached beam decoding with each model's reference decoder on val images."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.food500_cap import CaptionEvalDataset, collate_eval
from foodlens.datasets.transforms import build_transforms
from evaluate_caption_decoding_grid import (CHECKPOINTS, _beam_cached_batch,
                                            _load_model, _load_jsonl)


@torch.inference_mode()
def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks = []
    for name, checkpoint_path in (("A1", args.a1_checkpoint), ("A2", args.a2_checkpoint),
                                  ("A3", args.a3_checkpoint)):
        checkpoint, config, vocab, model = _load_model(name, checkpoint_path, device)
        records = _load_jsonl(Path(config["paths"]["processed_dir"]) / "val.jsonl")
        _, transform = build_transforms(int(config["data"]["image_size"]))
        dataset = CaptionEvalDataset(records, config["paths"]["images_dir"], transform)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            collate_fn=collate_eval)
        images, _, filenames = next(iter(loader))
        images = images.to(device)
        raw = model.encode(images)
        visual = (raw,) if name == "A1" else raw[:3] if name == "A2" else (raw[0],)
        cached = _beam_cached_batch(model, name, visual, vocab, args.beam_size,
                                    args.max_length, args.length_penalty)
        reference = [model.generate_beam(images[index:index + 1], vocab.bos_id, vocab.eos_id,
                                         beam_size=args.beam_size, max_length=args.max_length,
                                         length_penalty=args.length_penalty)
                     for index in range(len(filenames))]
        matches = cached == reference
        checks.append({"model": name, "split": "val", "filenames": filenames,
                       "beam_size": args.beam_size, "length_penalty": args.length_penalty,
                       "max_length": args.max_length, "cached_sequences": cached,
                       "reference_sequences": reference, "exact_match": matches})
        model.to("cpu")
        del checkpoint, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not matches:
            raise AssertionError(f"Cached beam differs from reference for {name}: {filenames}")
    result = {"split": "val", "algorithm": "cached vectorized beam vs model.generate_beam",
              "checks": checks, "all_exact_match": all(row["exact_match"] for row in checks)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "all_exact_match": result["all_exact_match"],
                      "models": [row["model"] for row in checks], "samples_per_model": args.batch_size},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a1-checkpoint", type=Path, default=CHECKPOINTS["A1"])
    parser.add_argument("--a2-checkpoint", type=Path, default=CHECKPOINTS["A2"])
    parser.add_argument("--a3-checkpoint", type=Path, default=CHECKPOINTS["A3"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--length-penalty", type=float, default=0.7)
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "outputs/caption_decoding_grid_val/beam_implementation_check.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
