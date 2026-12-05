"""Plot one A2/A3 JSONL history without changing the recorded metrics."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "data/cache/matplotlib"))
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default="Caption model")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.history.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError(f"No training records found in {args.history}")
    epochs = [row["epoch"] for row in rows]
    output = args.output or args.history.with_name("training_curves.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    axes[0].plot(epochs, [row["train_token_ce"] for row in rows], marker="o", color="#1f77b4")
    axes[0].set(title=f"{args.model} training loss", xlabel="Epoch", ylabel="Token cross entropy")
    axes[0].grid(alpha=0.25)
    for key in ("BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D"):
        axes[1].plot(epochs, [row[key] for row in rows], marker="o", label=key)
    axes[1].set(title="Validation caption metrics", xlabel="Epoch", ylabel="Score")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    figure.suptitle(f"FoodLens {args.model}")
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
