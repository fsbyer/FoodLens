"""Load an A1/A2/A3 checkpoint and confirm autoregressive decoders run."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from foodlens.datasets.food500_cap import image_path
from foodlens.datasets.transforms import build_transforms
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "checkpoints/a1_food500/best.pt")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary(checkpoint["vocab_tokens"])
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    processed = config["paths"]["processed_dir"]
    rows = [json.loads(line) for line in (processed / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    transform = build_transforms(config["data"]["image_size"])[1]
    from PIL import Image
    with Image.open(image_path(config["paths"]["images_dir"], rows[0]["filename"])) as source:
        image = transform(source.convert("RGB")).unsqueeze(0).to(device)
    greedy = model.generate_greedy(image, vocab.bos_id, vocab.eos_id, config["data"]["max_caption_length"])[0]
    decoding = config.get("decoding", {})
    beam = model.generate_beam(image, vocab.bos_id, vocab.eos_id,
                               beam_size=int(decoding.get("beam_size", 3)),
                               max_length=int(config["data"]["max_caption_length"]),
                               length_penalty=float(decoding.get("length_penalty", 0.7)))
    output = {"checkpoint": str(args.checkpoint), "model": config["model"].get("name", "a1_cnn_gru"),
              "epoch": checkpoint["epoch"],
              "device": str(device), "filename": rows[0]["filename"],
              "reference": rows[0]["caption"], "greedy": vocab.decode(greedy),
              "beam": vocab.decode(beam), "beam_size": decoding.get("beam_size", 3)}
    output_dir = config["paths"]["output_dir"]
    target = args.output or (Path(output_dir) / "checkpoint_generation.json")
    if not target.is_absolute():
        target = PROJECT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
