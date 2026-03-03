#!/usr/bin/env python3
"""Plot params vs. accuracy for full-data training to use in the graphical abstract."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# --- Shared metadata ---------------------------------------------------------
with open("./utils/name2marker.json", "r", encoding="utf-8") as f:
    NAME_TO_MARKER = json.load(f)
with open("./utils/name2linestyle.json", "r", encoding="utf-8") as f:
    NAME_TO_LINESTYLE = json.load(f)

# Epochs to highlight to keep the plot clean
MARKEVERY = [1, 40, 80, 120, 160, 199]

# Category palette requested for the graphical abstract legend
CATEGORY_COLORS = {
    "LR-MTL (ours)": "#2ca02c",  # green
    "MTL variants (ours)": "#d62728",  # red
    "MLconv": "#1f77b4",  # blue
    "LR": "#ffd400",  # yellow
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot params + accuracy vs. epochs for the full training dataset only",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="CSV file that contains `[model] - model_params` and `[model] - val_accuracy` columns",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Path to save the generated figure",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Full training data",
        help="Optional plot title",
    )
    return parser.parse_args()


def extract_models(columns):
    """Return list of model base names from CSV columns."""
    models = []
    for col in columns:
        if col.endswith(" - model_params"):
            models.append(col.rsplit(" - model_params", 1)[0])
    return models


def categorize_model(name: str) -> str:
    """Map model names to the requested coarse legend categories."""
    lower = name.lower()
    if "lr-mtl" in lower:
        return "LR-MTL (ours)"
    if lower.startswith("mtl") or lower.startswith("original_mtl"):
        return "MTL variants (ours)"
    if "mlconv" in lower:
        return "MLconv"
    if lower.startswith("lr[") or lower.startswith("resnet") or "lr-" in lower:
        return "LR"
    # Fall back to LR so we do not miss plain baselines.
    return "LR"


def format_label(name: str) -> str:
    """Prettify model name for plotting labels (even though legend is color-based)."""
    if "[" in name and "]" in name:
        model, rest = name.split("[", 1)
        return f"{model}[{rest}"
    return name


def plot_single(ax, df, title):
    epochs = np.array(df["epoch"].tolist())
    mask = np.isin(epochs, MARKEVERY)
    epochs = epochs[mask]

    ax2 = ax.twinx()
    ax2.set_ylim(20, 101)
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))

    models = extract_models(df.columns)

    for name in models:
        param_col = f"{name} - model_params"
        acc_col = f"{name} - val_accuracy"

        if param_col not in df.columns or acc_col not in df.columns:
            continue

        params = df[param_col].to_numpy()[mask]
        acc = df[acc_col].to_numpy()[mask]

        category = categorize_model(name)
        color = CATEGORY_COLORS.get(category, "#333333")
        marker = NAME_TO_MARKER.get(name, "o")
        linestyle = NAME_TO_LINESTYLE.get(name, "-")
        label = format_label(name)

        ax.plot(
            epochs,
            params,
            color=color,
            marker=marker,
            linestyle=linestyle,
            alpha=0.65,
            markersize=6,
            label=label,
        )
        ax2.plot(
            epochs,
            acc,
            color=color,
            marker=marker,
            linestyle=linestyle,
            markersize=6,
            label=label,
        )

    # Axis labels and grid styling
    ax.set_xlabel("Epochs", fontsize=11)
    ax.set_ylabel("Number of parameters", color="orange", fontsize=11)
    ax.tick_params(axis="y", labelcolor="orange")
    ax.set_xticks([1] + list(range(40, 201, 40)))

    ax2.set_ylabel("Validation accuracy (%)", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="black")
    ax2.set_yticks([20] + list(range(40, 101, 20)))

    ax.set_title(title, fontsize=12)
    ax.grid(True, axis="x", linestyle="--", alpha=0.6, color="grey")
    ax.spines["top"].set_visible(False)

    return ax, ax2


def build_color_legend(ax):
    """Use color patches instead of per-model entries to keep the legend concise."""
    handles = [
        Line2D([0], [0], color=color, lw=3)
        for color in CATEGORY_COLORS.values()
    ]
    labels = list(CATEGORY_COLORS.keys())
    ax.legend(
        handles,
        labels,
        loc="lower right",
        frameon=True,
        fontsize=11,
        title="Model families",
        title_fontsize=11,
    )


def main():
    args = parse_args()
    data_path = Path(args.data_path)
    save_path = Path(args.save_path)

    df_full = pd.read_csv(data_path)

    fig, ax = plt.subplots(figsize=(4, 3))
    plot_single(ax, df_full, args.title)
    build_color_legend(ax)

    plt.tight_layout()
    fig.savefig(save_path, dpi=1000, bbox_inches="tight", pad_inches=0.01)
    print(f"Figure saved to {save_path}")


if __name__ == "__main__":
    main()
