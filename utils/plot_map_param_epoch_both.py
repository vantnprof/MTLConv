#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import json
import re
import numpy as np
from matplotlib.ticker import MaxNLocator


# --- Load configuration files (no changes here) ---
with open("./utils/nam2parameters.json", "r") as f:
    name2params = json.load(f)
with open("./utils/name2k.json", "r") as f:
    name2k = json.load(f)
with open("./utils/name2color.json", "r") as f:
    name2color = json.load(f)
with open("./utils/name2marker.json", "r") as f:
    name2marker = json.load(f)
with open("./utils/name2t.json", "r") as f:
    name2t = json.load(f)
with open("./utils/ignores.json", "r") as f:
    ignores = json.load(f)
with open("./utils/name2linestyle.json", 'r') as f:
    linestyles = json.load(f)

TARGET_EPOCHS = [1, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300]


def parse_args():
    parser = argparse.ArgumentParser(description="Plot params + accuracy vs epoch (full vs 2/3 data)")
    parser.add_argument("--data_path_full", type=str, required=True, help="CSV for full training dataset")
    parser.add_argument("--data_path_2_3", type=str, required=True, help="CSV for 2/3 training dataset")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save figure")
    return parser.parse_args()

def extract_models(columns):
    """Return list of model base names from CSV columns"""
    models = []
    for col in columns:
        if col.endswith(" - model_params"):
            base = col.replace(" - model_params", "")
            models.append(base)
    return models

def plot_single(ax, df, title):
    # ax.set_yscale('log')
    df = df[df['epoch'].isin(TARGET_EPOCHS)].copy()
    epochs = np.array(df["epoch"].tolist())
    epochs = epochs.tolist()
    ax2 = ax.twinx()
    # ax2.set_ylim(20, 101)
    # ax2.set_yscale('log')
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    
    models = extract_models(df.columns)

    for name in models:
        param_col = f"{name} - model_params"
        acc_col = f"{name} - metrics/mAP50(B)"

        if param_col not in df.columns or acc_col not in df.columns:
            continue
        
        params = df[param_col]
        map = np.round(df[acc_col]*100, 2).tolist()

        model = name.split("[")[0] if '[' in name else name.split("-")[0]
        config = "[" + re.search(r'\[(.*?)\]', name).group(1) + "]" if '[' in name else ""
        config = config.replace("lambda", r" $\lambda$")
        label = f"{model} {config}"

        ax.plot(epochs, params, color="orange",  marker=name2marker[name], linestyle=linestyles[name], alpha=0.6, markersize=6, label=label, markevery=1)
        ax2.plot(epochs, map, color=name2color[name], marker=name2marker[name], linestyle=linestyles[name], markersize=6, label=label, markevery=1)

    # Titles & style
    ax.set_xlabel("Epochs", fontsize=11)
    ax.set_ylabel("Parameters", color="orange", fontsize=11)
    ax.tick_params(axis="y", labelcolor="orange")
    ax2.set_ylabel("mAP@50 (%)", fontsize=11)
    ax.tick_params(axis="y", labelcolor="orange")
    ax2.tick_params(axis="y", labelcolor="black")  # right axis ticks
    # ax2.set_yticks([20]+list(range(40, 100+1, 20)))
    # ax.set_xticks([1]+list(range(40, 200+1, 40)))
    ax.set_xticks([1]+list(range(50, 300+1, 50)))
    ax.set_title(title, fontsize=11)
    grid_color = "grey"
    ax.grid('True', axis='x', linestyle="--", alpha=0.6, color=grid_color)
    ax.spines["top"].set_visible(False)

    return ax2

def plot_combined(df_full, df_23, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=False)
    
    ax2_refs = []  # store twin axes
    ax2_refs.append(plot_single(axes[0], df_full, "(a) Full training data"))
    ax2_refs.append(plot_single(axes[1], df_23, "(b) 2/3 training data"))

    # Build combined legend
    handles, labels = [], []
    for ax, ax2 in zip(axes, ax2_refs):
        for a in [ax, ax2]:
            h, l = a.get_legend_handles_labels()
            handles.extend(h)
            labels.extend(l)
    by_label = dict(zip(labels, handles))

    fig.legend(by_label.values(), by_label.keys(),
               loc="lower center", bbox_to_anchor=(0.5, -0.08),
               ncol=3, fontsize=11, frameon=True, columnspacing=1.5)

    plt.tight_layout()
    # fig.subplots_adjust(bottom=0.23)
    fig.savefig(save_path, dpi=1000, bbox_inches="tight", pad_inches=0.01)
    print(f"Figure saved to {save_path}")


if __name__ == "__main__":
    args = parse_args()
    df_full = pd.read_csv(args.data_path_full)
    df_23 = pd.read_csv(args.data_path_2_3)
    plot_combined(df_full, df_23, args.save_path)
