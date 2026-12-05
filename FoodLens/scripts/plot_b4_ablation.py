"""Plot B4 validation threshold/frequency/normalization ablation summaries."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "b4_validation_diagnostics_v2"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SOURCES = {
    "Class scale + BCE": OUT / "class_scale_v2" / "summary.json",
    "Global scale + BCE": OUT / "global_scale_v2" / "summary.json",
    "Class scale + weighted BCE": OUT / "pos_weight_raw" / "summary.json",
}
GROUPS = ["rare_lt5", "low_5_19", "medium_20_99", "frequent_ge100", "unseen_from_train"]
LABELS = ["<5", "5–19", "20–99", "≥100", "train-unseen"]
METRICS = ["precision_micro", "recall_micro", "f1_micro", "item_weight_mae_g"]
Y_LABELS = ["Precision", "Recall", "F1", "Item-weight MAE (g)"]


def main():
    summaries = {label: json.loads(path.read_text(encoding="utf-8")) for label, path in SOURCES.items()}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    x = np.arange(len(GROUPS))
    width = 0.24
    for axis, key, ylabel in zip(axes.ravel(), METRICS, Y_LABELS):
        for idx, (label, summary) in enumerate(summaries.items()):
            values = [summary["ingredient_frequency_group_metrics"][group][key] for group in GROUPS]
            axis.bar(x + (idx - 1) * width, values, width, label=label)
        axis.set_xticks(x, LABELS)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].set_title("Ingredient precision by train frequency")
    axes[0, 1].set_title("Ingredient recall by train frequency")
    axes[1, 0].set_title("Ingredient F1 by train frequency")
    axes[1, 1].set_title("Weight error on union of true and predicted items")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("B4 validation class-frequency analysis (threshold tuned on validation)")
    fig.tight_layout()
    fig.savefig(OUT / "frequency_group_comparison.png", dpi=170)
    plt.close(fig)

    thresholds = np.arange(0.05, 0.901, 0.025)
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, summary in summaries.items():
        rows = summary["threshold_scan"]
        ax.plot([row["threshold"] for row in rows], [row["ingredient_f1"] for row in rows],
                marker="o", ms=3, label=label)
        ax.axvline(summary["selected_threshold"], linestyle="--", alpha=0.35)
    ax.set(xlabel="Global ingredient probability threshold", ylabel="Micro F1",
           title="Validation threshold sweep")
    ax.set_xticks(thresholds[::4])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_sweep_comparison.png", dpi=170)
    plt.close(fig)

    print(json.dumps({"plots": [str(OUT / "frequency_group_comparison.png"),
                                 str(OUT / "threshold_sweep_comparison.png")]}, indent=2))


if __name__ == "__main__":
    main()
