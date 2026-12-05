"""Intentional fixed-batch overfit check for the A1 training path."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from foodlens.datasets.food500_cap import CaptionTrainDataset, collate_train, load_records
from foodlens.datasets.transforms import build_transforms
from foodlens.models.a1_cnn_gru import A1CNNGRU
from foodlens.tokenizer import Vocabulary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/a1_food500.yaml")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    config = __import__("yaml").safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, data_cfg, model_cfg = config["paths"], config["data"], config["model"]
    image_root = (PROJECT / paths["images_dir"]).resolve()
    processed = (PROJECT / paths["processed_dir"]).resolve()
    cache_dir = (PROJECT / paths["weights_cache_dir"]).resolve()
    torch.hub.set_dir(str(cache_dir))
    vocab = Vocabulary.load(processed / "vocab.json")
    rows = [json.loads(line) for line in (processed / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
    transform = build_transforms(int(data_cfg["image_size"]))[1]
    dataset = CaptionTrainDataset(rows[:args.samples], image_root, vocab, transform,
                                  int(data_cfg["max_caption_length"]))
    images, captions, _ = next(iter(DataLoader(dataset, batch_size=len(dataset),
                                               collate_fn=lambda batch: collate_train(batch, vocab.pad_id))))
    images, captions = images.to(device), captions.to(device)
    model = A1CNNGRU(len(vocab.itos), vocab.pad_id, int(model_cfg["embedding_dim"]),
                     int(model_cfg["hidden_dim"]), float(model_cfg["dropout"]), bool(model_cfg["pretrained"])).to(device)
    model.set_encoder_trainable(())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    amp = device.type == "cuda" and bool(config["training"]["amp"])
    dtype = torch.float16 if config["training"]["amp_dtype"] == "float16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    targets = captions[:, 1:]
    mask = targets.ne(vocab.pad_id)

    @torch.inference_mode()
    def measure():
        model.eval()
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
            logits = model(images, captions[:, :-1])
            return float(F.cross_entropy(logits.reshape(-1, len(vocab.itos)), targets.reshape(-1),
                                         ignore_index=vocab.pad_id))

    initial = measure()
    curve = []
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
            logits = model(images, captions[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, len(vocab.itos)), targets.reshape(-1),
                                   ignore_index=vocab.pad_id)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 10 == 0 or step == 1:
            value = measure()
            curve.append({"step": step, "fixed_batch_token_ce": value})
            print(json.dumps(curve[-1]), flush=True)
            model.train()

    final = measure()
    output = {"device": str(device), "samples": len(dataset), "steps": args.steps,
              "initial_fixed_batch_token_ce": initial, "final_fixed_batch_token_ce": final,
              "decreased": final < initial, "curve": curve}
    output_path = PROJECT / "outputs/a1_overfit/overfit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    checkpoint_path = PROJECT / "checkpoints/a1_overfit.pt"
    torch.save({"model": model.state_dict(), "vocab_tokens": vocab.itos, "config": config,
                "steps": args.steps, "initial_loss": initial, "final_loss": final}, checkpoint_path)
    print(json.dumps(output, indent=2))
    if not output["decreased"]:
        raise SystemExit("Fixed-batch overfit check did not reduce loss")


if __name__ == "__main__":
    main()
