"""Read-only comparison of patch-feature diversity on a fixed validation subset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.food500_cap import image_path
from foodlens.datasets.transforms import build_transforms
from foodlens.models.build import build_caption_model
from foodlens.tokenizer import Vocabulary


class FixedImageDataset(Dataset):
    def __init__(self, names, root: Path, transform):
        self.names, self.root, self.transform = names, root, transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(image_path(self.root, name)) as image:
            tensor = self.transform(image.convert("RGB"))
        return name, tensor


@torch.inference_mode()
def measure(checkpoint_path: Path, names: list[str], batch_size: int, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    vocab = Vocabulary(checkpoint["vocab_tokens"])
    model = build_caption_model(config, len(vocab.itos), vocab.pad_id, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    _, transform = build_transforms(int(config["data"]["image_size"]))
    dataset = FixedImageDataset(names, Path(config["paths"]["images_dir"]), transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    pooled_rows, token_std_rows, grid = [], [], None
    for _, images in loader:
        patches, grid = model.encoder(images.to(device))
        patches = patches.float()
        pooled_rows.append(patches.mean(dim=1).cpu())
        token_std_rows.extend(patches.std(dim=1).mean(dim=1).cpu().tolist())
    pooled = torch.cat(pooled_rows)
    normalized = torch.nn.functional.normalize(pooled, dim=-1)
    similarities = normalized @ normalized.T
    pairwise = similarities[~torch.eye(len(names), dtype=torch.bool)]
    return {
        "checkpoint": str(checkpoint_path.relative_to(PROJECT)),
        "backbone": config["model"].get("backbone_name"),
        "split": "validation",
        "sample_count": len(names),
        "grid": list(grid),
        "mean_pairwise_cosine_of_pooled_patch_features": float(pairwise.mean()),
        "p10_pairwise_cosine": float(torch.quantile(pairwise, 0.1)),
        "p90_pairwise_cosine": float(torch.quantile(pairwise, 0.9)),
        "mean_per_image_patch_feature_std": sum(token_std_rows) / len(token_std_rows),
        "sample_manifest": names,
        "note": "Diagnostic only: validation images are used to measure feature diversity; no labels or metric values are read.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=[
        PROJECT / "checkpoints/a3_food500_8gb/best.pt",
        PROJECT / "checkpoints/a3_clip_food500_8gb/best.pt",
    ])
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "outputs/caption_enhancement_analysis/encoder_feature_diversity.json")
    args = parser.parse_args()
    first = torch.load(args.checkpoints[0], map_location="cpu", weights_only=False)
    processed = Path(first["config"]["paths"]["processed_dir"])
    rows = [json.loads(line) for line in (processed / "val.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    names = [row["filename"] for row in rows[:args.samples]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = [measure(path.resolve(), names, args.batch_size, device) for path in args.checkpoints]
    result = {"device": str(device), "models": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "device": str(device),
                      "models": [{key: value for key, value in model.items()
                                  if key != "sample_manifest"} for model in results]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
