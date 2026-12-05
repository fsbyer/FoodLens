"""Render an A2 word-attention overlay for a training image."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from foodlens.datasets.food500_cap import image_path
from foodlens.datasets.transforms import build_transforms, IMAGENET_MEAN, IMAGENET_STD
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = checkpoint["config"]
    if config["model"]["name"] != "a2_cnn_grid_attention_gru":
        raise ValueError("Attention visualization requires an A2 checkpoint")
    vocab = Vocabulary(checkpoint["vocab_tokens"])
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = [json.loads(line) for line in
            (config["paths"]["processed_dir"] / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line]
    row = rows[args.sample_index]
    image_file = image_path(config["paths"]["images_dir"], row["filename"])
    with Image.open(image_file) as source:
        source = source.convert("RGB")
        image = build_transforms(config["data"]["image_size"])[1](source).unsqueeze(0).to(device)
    with torch.inference_mode():
        sequences, attention = model.generate_greedy(
            image, vocab.bos_id, vocab.eos_id, args.max_length, return_attention=True)
    ids = sequences[0]
    words = [vocab.itos[int(token_id)] for token_id in ids]
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    rgb = (image[0].cpu() * std + mean).permute(1, 2, 0).clamp(0, 1).numpy()
    count = min(len(ids), attention.shape[1])
    figure, axes = plt.subplots(1, count + 1, figsize=(3.2 * (count + 1), 3.5), squeeze=False)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Input image")
    axes[0, 0].axis("off")
    for index in range(count):
        axis = axes[0, index + 1]
        axis.imshow(rgb)
        heatmap = attention[0, index].float().cpu().numpy()
        axis.imshow(heatmap, cmap="jet", alpha=0.45,
                    extent=(0, rgb.shape[1], rgb.shape[0], 0), interpolation="bilinear")
        axis.set_title(words[index] if index < len(words) else "token")
        axis.axis("off")
    figure.suptitle(f"A2 word attention | {row['filename']}")
    figure.tight_layout()
    output = args.output or (PROJECT / "outputs/a2_attention_example.png")
    if not output.is_absolute():
        output = PROJECT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(json.dumps({"filename": row["filename"], "caption": row["caption"],
                      "generated": vocab.decode(ids), "attention_grid": list(attention.shape[-2:]),
                      "image": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
