"""Frozen B1 prediction-only entry for validation regression and final test inference."""
from __future__ import annotations

import argparse
import hashlib
import json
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

from foodlens.datasets.nutrition5k import load_split
from foodlens.datasets.nutrition_json import NutritionJsonTokenizer
from foodlens.datasets.transforms import build_transforms
from foodlens.models.b1_structured_json import B1StructuredJsonGenerator
from foodlens.training.train_a1 import _autocast, pick_device
from scripts.evaluate_b1_constrained_decoding import _parse_outputs, _training_limits, constrained_generate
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


def run(args):
    if args.split == "test" and not args.confirm_test:
        raise ValueError("Test inference is frozen; pass --confirm-test only for the final evaluation.")
    checkpoint_path = (args.checkpoint if args.checkpoint.is_absolute() else PROJECT / args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in ("paths", "data", "model", "training"))
    annotations_dir = Path(paths["annotations_dir"])
    if not annotations_dir.is_absolute():
        annotations_dir = (PROJECT / annotations_dir).resolve()
    image_root = Path(paths["image_root"])
    if not image_root.is_absolute():
        image_root = (PROJECT / image_root).resolve()
    records = load_image_index(annotations_dir, args.split)
    ids = [row["dish_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate {args.split} dish IDs")
    if args.split == "test":
        freeze = json.loads((PROJECT / "configs/nutrition5k_final_test_freeze.json").read_text(encoding="utf-8"))
        expected = freeze["test_split"]
        digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        if len(ids) != expected["expected_samples"] or digest != expected["id_order_sha256"]:
            raise ValueError("Test IDs or count do not match the frozen test manifest")
    missing = [row["image"] for row in records
               if not image_root.joinpath(*row["image"].replace("\\", "/").split("/")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} {args.split} images missing; first={missing[:3]}")
    train_records = load_split(annotations_dir, "train")
    numeric_caps, train_maxima, max_items, repeated_digit_max = _training_limits(train_records)
    tokenizer_path = Path(paths["tokenizer"])
    if not tokenizer_path.is_absolute():
        tokenizer_path = (PROJECT / tokenizer_path).resolve()
    freeze = json.loads((PROJECT / "configs/nutrition5k_final_test_freeze.json").read_text(encoding="utf-8"))
    frozen_b1 = freeze["models"]["B1-Free"]
    if _sha256(checkpoint_path).upper() != frozen_b1["checkpoint_sha256"].upper():
        raise ValueError("B1 checkpoint hash does not match the frozen protocol")
    if _sha256(tokenizer_path).upper() != frozen_b1["tokenizer_sha256"].upper():
        raise ValueError("B1 tokenizer hash does not match the frozen protocol")
    tokenizer = NutritionJsonTokenizer.load(tokenizer_path)
    _, transform = build_transforms(int(data_cfg["image_size"]))
    dataset = ImageOnlyDataset(records, image_root, transform)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0,
                        pin_memory=torch.cuda.is_available())
    device = pick_device(config.get("device", "auto"))
    weights_cache = Path(paths.get("weights_cache_dir", "data/cache/torch"))
    if not weights_cache.is_absolute():
        weights_cache = PROJECT / weights_cache
    torch.hub.set_dir(str(weights_cache))
    model = B1StructuredJsonGenerator(
        len(tokenizer.tokens), tokenizer.pad_id, d_model=int(model_cfg["d_model"]),
        num_heads=int(model_cfg["num_heads"]), decoder_layers=int(model_cfg["decoder_layers"]),
        feedforward_dim=int(model_cfg["feedforward_dim"]), max_length=int(data_cfg["max_sequence_length"]),
        dropout=float(model_cfg["dropout"]), pretrained=False,
        backbone_name=str(model_cfg["backbone_name"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    amp_dtype = torch.bfloat16 if str(train_cfg.get("amp_dtype", "float16")).lower() == "bfloat16" else torch.float16
    amp_enabled = bool(train_cfg.get("amp", True) and device.type == "cuda")
    constraints = {
        "B1-Free": None,
        "B1-Numeric": {"numeric_caps": numeric_caps, "max_items": max_items,
                       "repeated_digit_max": repeated_digit_max},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for label, limits in constraints.items():
        outputs = []
        started = time.perf_counter()
        for batch in tqdm(loader, desc=f"{label} {args.split}"):
            images = batch["image"].to(device, non_blocking=True)
            if limits is None:
                with _autocast(device, amp_enabled, amp_dtype):
                    sequences = model.generate_greedy(images, tokenizer.bos_id, tokenizer.eos_id,
                                                      int(data_cfg["max_sequence_length"]))
            else:
                sequences = constrained_generate(model, images, tokenizer,
                    int(data_cfg["max_sequence_length"]), amp_enabled, amp_dtype, limits)
            for dish_id, image_rel, sequence in zip(batch["dish_id"], batch["image_path"], sequences):
                raw = tokenizer.decode(sequence)
                outputs.append({"dish_id": dish_id, "image": image_rel,
                                "generated_token_count": len(sequence),
                                "raw_text": raw, "prediction": _parse_outputs([raw])[0]})
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        out_dir = args.output_dir / label / args.split
        out_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = out_dir / "predictions.jsonl"
        with prediction_path.open("w", encoding="utf-8") as stream:
            for row in outputs:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = {"model": label, "split": args.split, "samples": len(outputs),
                   "unique_ids": len({row['dish_id'] for row in outputs}),
                   "checkpoint": str(checkpoint_path), "checkpoint_sha256": _sha256(checkpoint_path),
                   "tokenizer": str(tokenizer_path), "image_size": int(data_cfg["image_size"]),
                   "decoding": "greedy", "numeric_constraints_source": "train split only",
                   "inference_seconds": elapsed, "samples_per_second": len(outputs) / max(elapsed, 1e-9),
                   "amp": amp_enabled, "amp_dtype": str(amp_dtype).replace("torch.", ""),
                   "max_sequence_length": int(data_cfg["max_sequence_length"]),
                   "prediction_file": str(prediction_path)}
        (out_dir / "run_metadata.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
        summaries.append(summary)
    top = {"split": args.split, "samples": len(records), "test_confirmed": bool(args.confirm_test),
           "constraints": {"train_maxima": train_maxima, "numeric_caps": numeric_caps,
                           "max_items": max_items, "repeated_digit_max": repeated_digit_max},
           "runs": summaries}
    (args.output_dir / f"B1_{args.split}_manifest.json").write_text(
        json.dumps(top, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(top, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT / "checkpoints/b1_nutrition5k_student_continue30/best.pt")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/final_task2_test/predictions")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
