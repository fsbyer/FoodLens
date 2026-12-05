"""Prediction-only entry for the frozen B4 test candidates; never scans thresholds."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import build_ingredient_vocab, load_split
from foodlens.datasets.transforms import build_transforms
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.training.nutrition_objectives import B4TargetStats, b4_prediction_to_json
from foodlens.training.train_a1 import _autocast, pick_device
from scripts.nutrition5k_index import load_image_index


class ImageOnlyDataset(Dataset):
    def __init__(self, rows, image_root, transform):
        self.rows, self.image_root, self.transform = rows, Path(image_root), transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.image_root.joinpath(*row["image"].replace("\\", "/").split("/"))
        with Image.open(path) as source:
            image = source.convert("RGB")
        return {"image": self.transform(image), "dish_id": row["dish_id"], "image_path": row["image"]}


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(root: Path, path):
    path = Path(path)
    return path if path.is_absolute() else (root / path).resolve()


def _load_freeze_config(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") not in {"frozen", "test_not_run"}:
        raise ValueError("B4 test configuration is not frozen")
    return payload


@torch.inference_mode()
def _infer_candidate(label, specification, records, args, freeze):
    checkpoint_path = _resolve(PROJECT, specification["checkpoint"])
    if _sha256(checkpoint_path).upper() != specification["checkpoint_sha256"].upper():
        raise ValueError(f"{label}: checkpoint hash does not match the frozen protocol")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in ("paths", "data", "model", "training"))
    annotations_dir = _resolve(PROJECT, paths["annotations_dir"])
    image_root = _resolve(PROJECT, paths["image_root"])
    if Path(args.annotations_dir).resolve() != annotations_dir:
        raise ValueError(f"Frozen B4 checkpoint expects annotations at {annotations_dir}")
    if Path(args.image_root).resolve() != image_root:
        raise ValueError(f"Frozen B4 checkpoint expects images at {image_root}")

    train_records = load_split(annotations_dir, "train")
    vocab = build_ingredient_vocab(train_records)
    stats = B4TargetStats.from_dict(checkpoint["target_stats"])
    names = tuple(name for name, _ in sorted(vocab.items(), key=lambda pair: pair[1]))
    if names != stats.ingredient_names:
        raise ValueError(f"{label}: checkpoint ingredient vocabulary differs from train-derived vocabulary")
    threshold = float(specification["threshold"])
    frozen_test_threshold = float(specification.get("test_threshold", specification["threshold"]))
    if args.split == "test" and threshold != frozen_test_threshold:
        raise ValueError(f"{label}: test threshold must remain {frozen_test_threshold}")

    _, transform = build_transforms(int(data_cfg["image_size"]))
    dataset = ImageOnlyDataset(records, image_root, transform)
    batch_size = min(8, int(train_cfg.get("batch_size", 8)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=int(data_cfg.get("num_workers", 0)),
                        pin_memory=torch.cuda.is_available())
    device = pick_device(config.get("device", "auto"))
    model = B4NutritionNet(len(vocab), backbone_name=str(model_cfg["backbone_name"]),
                           dropout=float(model_cfg["dropout"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    # The frozen B4 validation predictions were produced in FP32; preserve that inference mode.
    amp_dtype = torch.float32
    amp_enabled = False
    outputs, started = [], time.perf_counter()
    for batch in tqdm(loader, desc=f"{label} {args.split}"):
        images = batch["image"].to(device, non_blocking=True)
        with _autocast(device, amp_enabled, amp_dtype):
            model_outputs = model(images)
        logits = model_outputs["ingredient_logits"].float().cpu()
        normalized_mass = model_outputs["item_mass_normalized"].float().cpu()
        normalized_dish = model_outputs["dish_nutrition_normalized"].float().cpu()
        for index, (dish_id, image_rel) in enumerate(zip(batch["dish_id"], batch["image_path"])):
            one = {key: model_outputs[key][index:index + 1] for key in
                   ("ingredient_logits", "item_mass_normalized", "dish_nutrition_normalized")}
            prediction = b4_prediction_to_json(one, stats, threshold=threshold)
            all_items = b4_prediction_to_json(one, stats, threshold=0.0)["items"]
            probability = torch.sigmoid(logits[index]).tolist()
            row = {
                "dish_id": dish_id,
                "image": image_rel,
                "prediction": prediction,
                "prediction_json": json.dumps(prediction, ensure_ascii=False, separators=(",", ":")),
                "raw_outputs": {
                    "ingredient_names": list(names),
                    "ingredient_probabilities": probability,
                    "item_mass_normalized": normalized_mass[index].tolist(),
                    "dish_nutrition_normalized": normalized_dish[index].tolist(),
                    "conditional_item_weight_g": [item["weight_g"] for item in all_items],
                },
            }
            if not all(math.isfinite(value) for value in probability):
                raise FloatingPointError(f"Non-finite B4 probability at {dish_id}")
            outputs.append(row)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    out_dir = args.output_dir / label / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = out_dir / "predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as stream:
        for row in outputs:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {
        "model": label, "split": args.split, "samples": len(outputs),
        "unique_ids": len({row['dish_id'] for row in outputs}),
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": _sha256(checkpoint_path),
        "threshold": threshold, "threshold_source": specification["threshold_source"],
        "threshold_search_performed": False, "image_size": int(data_cfg["image_size"]),
        "ingredient_vocab_source": "training split only", "inference_seconds": elapsed,
        "samples_per_second": len(outputs) / max(elapsed, 1e-9),
        "amp": amp_enabled, "amp_dtype": "float32",
        "prediction_file": str(prediction_path),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--model-label", choices=("B4-Base", "B4-ClassWeighted", "all"), default="all")
    parser.add_argument("--freeze-config", type=Path,
                        default=PROJECT / "configs/nutrition5k_final_test_freeze.json")
    parser.add_argument("--annotations-dir", type=Path, default=PROJECT.parent / "annotations")
    parser.add_argument("--image-root", type=Path, default=PROJECT.parent)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/final_task2_test/predictions")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_test:
        parser.error("test inference requires --confirm-test")
    freeze = _load_freeze_config(args.freeze_config)
    records = load_image_index(args.annotations_dir, args.split)
    ids = [row["dish_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate {args.split} dish IDs")
    if args.split == "test":
        expected = freeze["test_split"]
        digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        if len(ids) != expected["expected_samples"] or digest != expected["id_order_sha256"]:
            raise ValueError("Test IDs or count do not match the frozen test manifest")
    missing = [row["image"] for row in records
               if not args.image_root.joinpath(*row["image"].replace("\\", "/").split("/")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} {args.split} images missing; first={missing[:3]}")
    labels = ("B4-Base", "B4-ClassWeighted") if args.model_label == "all" else (args.model_label,)
    results = [_infer_candidate(label, freeze["models"][label], records, args, freeze)
               for label in labels]
    print(json.dumps({"split": args.split, "samples": len(records), "test_confirmed": args.confirm_test,
                      "runs": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
