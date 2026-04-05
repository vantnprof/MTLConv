from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import json
import argparse
import re
from utils import smooth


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
    
markevery = [1, 40, 80, 120, 160, 199]  # Mark every nth point for visibility in the plot

FALLBACK_COLORS = {
    "Rk-MTL": "#228B22",
}

RKMTL_MARKERS_BY_TAU = {
    0.90: "v",
    0.3: "o",
    0.01: "s",
}

RKMTL_LINESTYLES_BY_TAU = {
    0.90: "-",
    0.3: "--",
    0.01: "-.",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot mAP50 vs Number of Parameters")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the CSV file containing mAP50 and parameters data")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the plot")
    parser.add_argument("--smooth_ratio", type=float, default=0, required=False, help="Used for moving average plotting")
    return parser.parse_args()


def get_display_model_name(name):
    model = name.split("[")[0] if "[" in name else name.split("-")[0]
    if model == "MTL":
        return "D-MTL"
    return model


def parse_tau_from_name(name):
    match = re.search(r"tau=([0-9]*\.?[0-9]+)", name)
    return float(match.group(1)) if match else None


def format_config_math(name):
    if "[" not in name:
        return ""

    config_match = re.search(r"\[(.*?)\]", name)
    if config_match is None:
        return ""

    formatted_parts = []
    for item in config_match.group(1).split(","):
        item = item.strip()
        if "=" not in item:
            continue
        key, value = [part.strip() for part in item.split("=", 1)]
        if key == "lambda":
            key = r"\lambda"
        elif key == "tau":
            key = r"\tau"
        formatted_parts.append(f"${key}={value}$")

    if not formatted_parts:
        return ""
    return "[" + ", ".join(formatted_parts) + "]"


def plot_map_over_epochs(epochs, map_values_dict: dict, ylabel="", saving_path:str=None, smooth_ratio: float=0.0):
    def extract_percentage(name):
        try:
            return name2k[name]
        except Exception:
            if name.startswith("Rk-MTL"):
                tau_value = parse_tau_from_name(name)
                return tau_value if tau_value is not None else 0.0
            return 0.0

    def format_percentage(name):
        if "[" not in name or name not in name2k:
            return ""
        return "(" + str(round(name2k[name] * 100, 2)) + "%)"

    def resolve_marker(name):
        if name in name2marker:
            return name2marker[name]
        if name.startswith("Rk-MTL"):
            tau_value = parse_tau_from_name(name)
            if tau_value in RKMTL_MARKERS_BY_TAU:
                return RKMTL_MARKERS_BY_TAU[tau_value]
        return "o"

    def resolve_color(name):
        if name in name2color:
            return name2color[name]
        model = name.split("[")[0] if "[" in name else name.split("-")[0]
        return FALLBACK_COLORS.get(model, "#444444")

    def resolve_linestyle(name):
        if name in linestyles:
            return linestyles[name]
        if name.startswith("Rk-MTL"):
            tau_value = parse_tau_from_name(name)
            if tau_value in RKMTL_LINESTYLES_BY_TAU:
                return RKMTL_LINESTYLES_BY_TAU[tau_value]
        return "-"

    # Group keys
    groups = {
        'LR': [],
        'MLconv': [],
        'MTL': [],
        'LR-MTL': [],
        'ResNet101': [],
        'Rk-MTL': [],
    }
    for name, _ in map_values_dict.items():
        if name.startswith("LR-MTL"):
            groups['LR-MTL'].append(name)
        elif name.startswith("Rk-MTL"):
            groups['Rk-MTL'].append(name)
        elif name.startswith("MTL"):
            groups['MTL'].append(name)
        elif name.startswith("LR"):
            groups['LR'].append(name)
        elif name.startswith("MLconv"):
            groups['MLconv'].append(name)
        elif name.startswith("ResNet101"):
            groups['ResNet101'].append(name)

    # Sort within each group by descending percentage
    for k in groups:
        groups[k] = sorted(groups[k], key=extract_percentage, reverse=True)

    # Desired order: LR → MLconv → MTL → LR-MTL → Rk-MTL → ResNet101
    ordered_names = []
    for g in ['LR', 'MLconv', 'MTL', 'LR-MTL', 'Rk-MTL', 'ResNet101']:
        ordered_names.extend(groups[g])

    fig, ax = plt.subplots(figsize=(3, 2.5))
    for name in ordered_names:
        if name not in map_values_dict:
            continue
        map_values = map_values_dict[name]
        x = np.array(epochs)
        y = np.array(map_values)
        mask = np.isin(x, markevery)
        x = x[mask].tolist()
        y = y[mask].tolist()
        valid_pairs = [(epoch, value) for epoch, value in zip(x, y) if not pd.isna(value)]
        if not valid_pairs:
            continue
        x, y = zip(*valid_pairs)
        x = list(x)
        y = list(y)
        y = smooth(y, smooth_ratio)
        model = get_display_model_name(name)
        config = format_config_math(name)
        percentage = format_percentage(name)
        label = " ".join(part for part in [model, config, percentage] if part)
        marker = resolve_marker(name)
        color = resolve_color(name)
        linestyle = resolve_linestyle(name)
        ax.plot(x, y, label=label, marker=marker, color=color, linestyle=linestyle, markersize=5)

    ax.legend(loc='best', fontsize=8)
    ax.set_ylim(0, 100)
    grid_color = 'grey'
    ax.grid(True, axis='x', color=grid_color)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(grid_color)
    ax.spines['bottom'].set_color(grid_color)
    ax.set_xlabel("Epochs", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks([1]+list(range(40, 200+1, 40)))
    # ax.set_title("", fontsize=9)
    ax.xaxis.set_tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(saving_path, dpi=1000, bbox_inches='tight', pad_inches=0)
    

def read_data_from_file(file_path):
    """
    Read epochs and mAP values from a file.

    :param file_path: Path to the file containing epochs and mAP values.
    :return: Tuple of lists (epochs, map_values).
    """
    acc_values_dict = {}
    df = pd.read_csv(file_path)
    # epochs = [1, 5, 10, 15, 20, 25, 35, 40, 45, 50, 55, 65, 70, 75, 80, 85, 90, 95, 100]
    # epochs = [1, 20, 40, 60, 80, 100]
    epochs = df['epoch'].tolist()
    # epochs = list(range(0, 101, 1))
    epochs[0] = 1
    indices = [e-1 for e in epochs]
    epochs = df['epoch'][indices].tolist()
    for column in df.columns:
        key = column.split(" ")[0].strip()
        # key = "-".join(column.split(" ")[0].strip().split("-")[0:-1])
        is_supported_rkmtl = key.startswith("Rk-MTL[")
        if key == "epoch" or key in ignores or (key not in name2params and not is_supported_rkmtl):
            print(f"Column '{column}' not found in name2params. Skipping...")
            continue
        map_values = df[column][indices].tolist()
        acc_values_dict[key] = map_values
    acc_values_dict = dict(sorted(acc_values_dict.items(), key=lambda item: item[0]))
    return epochs, acc_values_dict


def plot_multiple_acc_figures(data_path, save_path, smooth_ratio):
    epochs, acc_values_dict = read_data_from_file(data_path)
    y_label = "Validation accuracy (%)"

    fig_groups = {
        "fig1": ["ResNet101-CIFAR10", "MTL[T=3]-ResNet101-CIFAR10", "LR-MTL[T=3,lambda=0.03]-ResNet101-CIFAR10", "LR-MTL[T=3,lambda=0.05]-ResNet101-CIFAR10", "MTL[T=4]-ResNet101-CIFAR10", "MLconv[R=8]-ResNet101-CIFAR10", "LR[K=300]-ResNet101-CIFAR10"],
        "fig2": ["ResNet101-CIFAR10", "MTL[T=15]-ResNet101-CIFAR10", "LR-MTL[T=15,lambda=0.1]-ResNet101-CIFAR10", "LR-MTL[T=15,lambda=0.15]-ResNet101-CIFAR10", "MTL[T=16]-ResNet101-CIFAR10", "MLconv[R=6]-ResNet101-CIFAR10", "LR[K=260]-ResNet101-CIFAR10"],
        "fig3": ["ResNet101-CIFAR10", "MTL[T=42]-ResNet101-CIFAR10", "LR-MTL[T=42,lambda=0.05]-ResNet101-CIFAR10", "LR-MTL[T=42,lambda=0.2]-ResNet101-CIFAR10", "MTL[T=43]-ResNet101-CIFAR10", "MLconv[R=4]-ResNet101-CIFAR10", "LR[K=229]-ResNet101-CIFAR10"],
        "fig4": ["ResNet101-CIFAR10", "Rk-MTL[tau=0.9]-ResNet101-CIFAR10", "Rk-MTL[tau=0.3]-ResNet101-CIFAR10", "Rk-MTL[tau=0.01]-ResNet101-CIFAR10"],
    }
    if '-25' in data_path:
            fig_groups = {
            "fig1": ["ResNet101-CIFAR10-25", "MTL[T=3]-ResNet101-CIFAR10-25", "LR-MTL[T=3,lambda=0.03]-ResNet101-CIFAR10-25", "LR-MTL[T=3,lambda=0.05]-ResNet101-CIFAR10-25", "MTL[T=4]-ResNet101-CIFAR10-25", "MLconv[R=8]-ResNet101-CIFAR10-25", "LR[K=300]-ResNet101-CIFAR10-25"],
            "fig2": ["ResNet101-CIFAR10-25", "MTL[T=15]-ResNet101-CIFAR10-25", "LR-MTL[T=15,lambda=0.1]-ResNet101-CIFAR10-25", "LR-MTL[T=15,lambda=0.15]-ResNet101-CIFAR10-25", "MTL[T=16]-ResNet101-CIFAR10-25", "MLconv[R=6]-ResNet101-CIFAR10-25", "LR[K=260]-ResNet101-CIFAR10-25"],
            "fig3": ["ResNet101-CIFAR10-25", "MTL[T=42]-ResNet101-CIFAR10-25", "LR-MTL[T=42,lambda=0.05]-ResNet101-CIFAR10-25", "LR-MTL[T=42,lambda=0.2]-ResNet101-CIFAR10-25", "MTL[T=43]-ResNet101-CIFAR10-25", "MLconv[R=4]-ResNet101-CIFAR10-25", "LR[K=229]-ResNet101-CIFAR10-25"],
            "fig4": ["ResNet101-CIFAR10-25", "Rk-MTL[tau=0.9]-ResNet101-CIFAR10-25", "Rk-MTL[tau=0.3]-ResNet101-CIFAR10-25", "Rk-MTL[tau=0.01]-ResNet101-CIFAR10-25"],
        }

    for suffix, names in fig_groups.items():
        filtered_map = {k: v for k, v in acc_values_dict.items() if k in names}
        save_fig_path = save_path.replace(".png", f"_{suffix}.png")
        plot_map_over_epochs(epochs, filtered_map, ylabel=y_label, saving_path=save_fig_path, smooth_ratio=smooth_ratio)
        print(f"Saved: {save_fig_path}")


if __name__ == '__main__':
    args = parse_args()
    plot_multiple_acc_figures(args.data_path, args.save_path, args.smooth_ratio)
