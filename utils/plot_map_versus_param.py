from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import json
import argparse
import re
import matplotlib.patches as mpatches

# --- Load configuration files ---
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

another_ignores = {}

def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Plot mAP vs Number of Parameters for one dataset")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the CSV dataset.")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the plot.")
    return parser.parse_args()

def read_data_from_file(file_path):
    """Reads and processes model performance data from a CSV file."""
    df = pd.read_csv(file_path)
    map_param_dict = {}
    for _, row in df.iterrows():
        name = row["Name"].strip()
        print("Processing:", name)
        if name not in name2params:
            print(f"Warning: {name} not found in name2params. Skipping...")
            continue
        if name in ignores or name in another_ignores:
            print(f"Warning: {name} was ignored. Skipping.")
            continue

        if "metrics/mAP50(B)" in df.columns:
            map_score = row["metrics/mAP50(B)"] * 100
        elif "metrics/mAP50-95(B)" in df.columns:
            map_score = row["metrics/mAP50-95(B)"] * 100
        else:
            raise KeyError("No valid mAP column found in CSV")

        map_param_dict[name] = {
            "param": name2params[name],
            "map": map_score
        }
    return dict(sorted(map_param_dict.items(), key=lambda item: item[0]))

def plot_map_chart(map_param_dict, y_label, saving_path, title):
    """Plots a single mAP vs parameters chart."""
    fig, ax = plt.subplots(figsize=(5, 4))

    legend_handles = []
    scatter_to_name_map = {}

    for name, values in map_param_dict.items():
        model = name.split("[")[0] if "[" in name else name.split("-")[0]

        if "[" in name:
            config_text = re.search(r"\[(.*?)\]", name).group(1)
            config_text = config_text.replace("lambda_ce", r"$\lambda$")
            config = f"[{config_text}]"
        else:
            config = ""

        percentage = f"({round(name2k[name]*100, 2)}%)" if name in name2k and "[" in name else ""

        label_parts = [model, config, percentage]
        label = " ".join(part for part in label_parts if part)

        sc = ax.scatter(
            values["param"] / 1e7,
            values["map"],
            marker=name2marker[name],
            color=name2color[name],
            label=label,
            s=100,
        )

        legend_handles.append(sc)
        scatter_to_name_map[sc] = name

    # --- Formatting ---
    ax.set_xlabel(r"Number of parameters ($\times 10^{7}$)", fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.set_title(title, fontsize=11)

    ymin = min(v["map"] for v in map_param_dict.values())
    ymax = max(v["map"] for v in map_param_dict.values())
    ax.set_ylim(ymin - 1, ymax + 1)

    ax.grid(True, which="both", axis="both", linestyle="--", color="grey", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Legend ---
    final_handles = legend_handles
    final_labels = [h.get_label() for h in final_handles]

    fig.legend(
        handles=final_handles,
        labels=final_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3,
        fontsize=9,
        frameon=True,
    )

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.35)

    fig.savefig(saving_path, dpi=600, bbox_inches="tight", pad_inches=0.1)
    print(f"Plot saved to {saving_path}")

if __name__ == "__main__":
    args = parse_args()

    map_data = read_data_from_file(args.data_path)
    y_axis_label = "mAP@50-95 (%)" if "map50-95" in args.data_path.lower() else "mAP@50 (%)"

    plot_map_chart(map_data, y_label=y_axis_label, saving_path=args.save_path, title="Model Performance")
