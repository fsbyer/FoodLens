"""Render compact plots from the saved B1/B4 JSONL training histories."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "foodlens_mplconfig"))
import matplotlib.pyplot as plt


def load_rows(model: str):
    history = ROOT / "outputs" / model / "history.jsonl"
    return [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_b1():
    rows = load_rows("b1_nutrition5k_student")
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    axes[0].plot(epochs, [row["train_token_ce"] for row in rows], marker="o", label="Train token CE")
    axes[0].plot(epochs, [row["val_token_ce"] for row in rows], marker="o", label="Validation token CE")
    axes[0].set(xlabel="Epoch", ylabel="Cross entropy", title="B1 teacher-forced loss")
    axes[0].grid(alpha=0.25); axes[0].legend()
    axes[1].plot(epochs, [row["json_valid_rate"] for row in rows], marker="o", label="JSON valid")
    axes[1].plot(epochs, [row["schema_compliance_rate"] for row in rows], marker="o", label="Schema compliant")
    axes[1].plot(epochs, [row["ingredient_f1"] for row in rows], marker="o", label="Ingredient F1")
    axes[1].set(xlabel="Epoch", ylabel="Validation score", ylim=(0, 1), title="B1 validation outputs")
    axes[1].grid(alpha=0.25); axes[1].legend()
    output = ROOT / "outputs" / "b1_nutrition5k_student" / "training_curves.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_b4():
    rows = load_rows("b4_nutrition5k_student")
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    axes[0, 0].plot(epochs, [row["train_total_loss"] for row in rows], marker="o")
    axes[0, 0].set(xlabel="Epoch", ylabel="Loss", title="B4 train loss")
    axes[0, 1].plot(epochs, [row["val_total_loss"] for row in rows], marker="o", color="tab:orange")
    axes[0, 1].set(xlabel="Epoch", ylabel="Loss", title="B4 validation loss")
    axes[1, 0].plot(epochs, [row["ingredient_f1"] for row in rows], marker="o", color="tab:green")
    axes[1, 0].set(xlabel="Epoch", ylabel="F1", ylim=(0, 1), title="Ingredient F1")
    axes[1, 1].plot(epochs, [row["item_weight_mae_g"] for row in rows], marker="o", color="tab:red")
    axes[1, 1].set(xlabel="Epoch", ylabel="MAE (g)", title="Item-weight MAE")
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    output = ROOT / "outputs" / "b4_nutrition5k_student" / "training_curves.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_b1()
    plot_b4()
