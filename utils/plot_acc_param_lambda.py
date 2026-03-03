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

def parse_args():
    parser = argparse.ArgumentParser(description="Plot params + accuracy vs lambda (full vs 2/5 data)")
    parser.add_argument("--data_path_full", type=str, required=True, help="CSV for full training dataset")
    parser.add_argument("--data_path_2_5", type=str, required=True, help="CSV for 2/5 training dataset")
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
    lambdas = np.array(df['lambda'].tolist())
    indices = range(1, len(lambdas)+1)
    ax2 = ax.twinx()
    # ax2.set_ylim(79, 88)
    # ax2.set_yscale('log')
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    
    models = extract_models(df.columns)

    for name in models:
        param_col = f"{name} - model_params"
        acc_col = f"{name} - val_accuracy"

        if param_col not in df.columns or acc_col not in df.columns:
            continue

        params = df[param_col]
        params = params.tolist()

        acc = df[acc_col]
        acc = acc.tolist()

        model = name.split("[")[0] if '[' in name else name.split("-")[0]
        config = "[" + re.search(r'\[(.*?)\]', name).group(1) + "]" if '[' in name else ""
        config = config.replace("lambda", r" $\lambda$")
        label = f"{model} {config}"
        marker = 'v' if "lr-mtl" in name.lower() else name2marker[name]
        linestyle = linestyles[name.split("LR-")[1]] if "lr-mtl" in name.lower() else linestyles[name]
        color = 'green' if "lr-mtl" in name.lower() else name2color[name]
        alpha = 0.9 if 'lr-mtl' in name.lower() else 0.4
        ax.plot(indices, params, color="orange",  marker=marker, linestyle=linestyle, alpha=alpha, markersize=6, label=label)
        ax2.plot(indices, acc, color=color, marker=marker, linestyle=linestyle, alpha=alpha, markersize=6, label=label)

    # Titles & style
    # ax.set_yscale('log')
    ax.set_xlabel(r"$\lambda$", fontsize=11)
    # ax.set_ylim(min_param-2e7, max_param+2e7)
    ax.set_ylabel("Number of parameters", color="orange", fontsize=11)
    ax2.set_ylabel("Validation accuracy (%)", fontsize=11)
    ax.tick_params(axis="y", labelcolor="orange")
    ax2.tick_params(axis="y", labelcolor="black")  # right axis ticks
    # ax2.set_yticks([20]+list(range(40, 100+1, 20)))
    ax.set_xticks(indices)
    ax.set_xticklabels([str(x) for x in lambdas])
    ax.set_title(title, fontsize=11)
    grid_color = "grey"
    ax.grid('True', axis='x', linestyle="--", alpha=0.6, color=grid_color)
    ax.spines["top"].set_visible(False)

    return ax2

def plot_combined(df_full, df_25, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), sharey=False)
    
    ax2_refs = []  # store twin axes
    ax2_refs.append(plot_single(axes[0], df_full, "(a) Full training data"))
    ax2_refs.append(plot_single(axes[1], df_25, "(b) 2/5 training data"))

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
    # fig.subplots_adjust(bottom=0.25)
    fig.savefig(save_path, dpi=1000, bbox_inches="tight", pad_inches=0.01)
    print(f"Figure saved to {save_path}")


if __name__ == "__main__":
    args = parse_args()
    df_full = pd.read_csv(args.data_path_full)
    df_25 = pd.read_csv(args.data_path_2_5)
    plot_combined(df_full, df_25, args.save_path)
