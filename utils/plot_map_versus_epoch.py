from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import json
import argparse
import re
from pathlib import Path
from utils import smooth
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset

# Markers to use for plotting
markevery = [0, 75, 150, 225, 299]
TARGET_EPOCHS = [1, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300]

with open("./utils/nam2parameters.json", "r") as f:
    name2params = json.load(f)
with open("./utils/name2k.json", "r") as f:
    name2k = json.load(f)
with open("./utils/name2color.json", "r") as f:
    name2color = json.load(f)
with open("./utils/name2marker.json", "r") as f:
    name2marker = json.load(f)
with open("./utils/name2k.json", "r") as f:
    name2layer = json.load(f)
with open("./utils/ignores.json", "r") as f:
    ignores = json.load(f)
with open("./utils/name2linestyle.json", "r") as f:
    linestyles = json.load(f)

FALLBACK_COLORS = {
    "Rk-MTL": "#228B22",
}

RKMTL_MARKERS_BY_TAU = {
    0.90: "v",
    0.87: "o",
    0.83: "s",
    0.81: "D",
}

RKMTL_LINESTYLES_BY_TAU = {
    0.90: "-",
    0.87: "--",
    0.83: "-.",
    0.81: ":",
}

def parse_args():
    parser = argparse.ArgumentParser(description="Plot mAP50 vs Number of Parameters")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the CSV file containing mAP50 and parameters data")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the plot")
    parser.add_argument("--smooth_ratio", type=float, default=0, required=False, help="Used for moving average plotting")
    return parser.parse_args()


def get_display_model_name(name):
    model = name.split("[")[0] if '[' in name else name.split("-")[0]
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


def simplify_rkmtl_name(name):
    return re.sub(r",\s*N=\d+", "", name)


def load_percentage_overrides(data_path):
    data_path_obj = Path(data_path)
    if "-23" in data_path_obj.name:
        candidate_path = data_path_obj.with_name("map_param_dotav1-23_v2.csv")
        baseline_name = "YOLO11x-DOTAv1-23"
    else:
        candidate_path = data_path_obj.with_name("map_param_dotav1_v2.csv")
        baseline_name = "YOLO11x-DOTAv1"

    if not candidate_path.exists():
        return {}

    df = pd.read_csv(candidate_path)
    if "Name" not in df.columns or "model/parameters" not in df.columns:
        return {}

    baseline_rows = df[df["Name"] == baseline_name]
    if baseline_rows.empty:
        return {}

    baseline_param = float(baseline_rows.iloc[0]["model/parameters"])
    if baseline_param == 0:
        return {}

    overrides = {}
    for _, row in df.iterrows():
        name = row["Name"]
        param_value = float(row["model/parameters"])
        percentage = round((param_value / baseline_param) * 100, 2)
        overrides[name] = percentage
        if name.startswith("Rk-MTL["):
            overrides[simplify_rkmtl_name(name)] = percentage
    return overrides


def plot_map_over_epochs(epochs, map_values_dict: dict, ylabel="", saving_path:str=None, smooth_ratio: float=0.7, percentage_overrides: dict | None = None):
    if percentage_overrides is None:
        percentage_overrides = {}

    def extract_percentage(name):
        try:
            return name2k[name]
        except Exception:
            if name in percentage_overrides:
                return percentage_overrides[name]
            if name.startswith("Rk-MTL"):
                tau_value = parse_tau_from_name(name)
                return tau_value if tau_value is not None else 0.0
            return 0.0

    def format_percentage(name):
        if "[" not in name:
            return ""
        if name in name2k:
            return "(" + str(round(name2k[name] * 100, 2)) + "%)"
        if name in percentage_overrides:
            return "(" + str(percentage_overrides[name]) + "%)"
        return ""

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
        model = name.split("[")[0] if '[' in name else name.split("-")[0]
        return FALLBACK_COLORS.get(model, "#444444")

    def resolve_linestyle(name):
        if name in linestyles:
            return linestyles[name]
        if name.startswith("Rk-MTL"):
            tau_value = parse_tau_from_name(name)
            if tau_value in RKMTL_LINESTYLES_BY_TAU:
                return RKMTL_LINESTYLES_BY_TAU[tau_value]
        return "-"
        
    groups = {
        'LR': [],
        'MLconv': [],
        'MTL': [],
        'LR-MTL': [],
        'Rk-MTL': [],
        'YOLO11x': [],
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
        elif name.startswith("YOLO11x"):
            groups['YOLO11x'].append(name)

    # Sort within each group by descending percentage
    for k in groups:
        groups[k] = sorted(groups[k], key=extract_percentage, reverse=True)

    # Desired order: LR → MLconv → MTL → LR-MTL → Rk-MTL → YOLO11x
    ordered_names = []
    for g in ['LR', 'MLconv', 'MTL', 'LR-MTL', 'Rk-MTL', 'YOLO11x']:
        ordered_names.extend(groups[g])

    fig, ax = plt.subplots(figsize=(3, 2.5))
    # for name, map_values in map_values_dict.items():
    #     if name not in name2params.keys():
    #         continue
    #     x = np.array(epochs)
    #     y = np.array(map_values, float)*100
    #     y = smooth(y, smooth_ratio)
    #     model = name.split("[")[0] if '[' in name else name.split("-")[0]
    #     config = "[" + re.search(r'\[(.*?)\]', name).group(1) + "]" if '[' in name else ""
    #     percentage = "(" + str(round(name2k[name]*100, 2))+ "%)" if "[" in name else ""
    #     label = f"{model} {config} {percentage}"
    #     label = label.replace("lambda", r" $\lambda$")
    #     marker = name2marker[name]
    #     color = name2color[name]
    #     linestyle = linestyles[name]
    #     # ax.plot(x, y, label=label, marker=marker, color=color, linestyle=linestyle, markersize=4, markevery=25, linewidth=1.5, alpha=0.9)
    #     ax.plot(x, y, label=label, marker=marker, color=color, linestyle=linestyle, markersize=5, markevery=1, linewidth=1.5, alpha=0.9)
    for name in ordered_names:
        if name not in map_values_dict:
            continue
        map_values = map_values_dict[name]
        x = np.array(epochs)
        y = np.array(map_values, float)*100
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
        ax.plot(x, y, label=label, marker=marker, color=color, linestyle=linestyle, markersize=5, markevery=1, linewidth=1.5, alpha=0.9)

    ax.legend(loc='best', fontsize=9)
    ax.set_ylim(0, 60)
    grid_color = 'grey'
    ax.grid(True, axis='x', color=grid_color)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(grid_color)
    ax.spines['bottom'].set_color(grid_color)
    ax.set_xlabel("Epochs", fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.set_xticks([1]+list(range(50, 300+1, 50)))
    ax.xaxis.set_tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(saving_path, dpi=1000, bbox_inches='tight', pad_inches=0)

# New function to plot multiple map figures for specified groups
def plot_multiple_map_figures(data_path, save_path, smooth_ratio):
    epochs, map_values_dict = read_data_from_file(data_path)
    percentage_overrides = load_percentage_overrides(data_path)
    y_label = "mAP@50 (%)"

    fig_groups = {
        "fig1": ["YOLO11x-DOTAv1", "MTL[T=16]-YOLO11x-DOTAv1", "MTL[T=17]-YOLO11x-DOTAv1", "LR-MTL[T=16,lambda=0.3]-YOLO11x-DOTAv1", "LR-MTL[T=16,lambda=0.4]-YOLO11x-DOTAv1", "MLconv[R=5]-YOLO11x-DOTAv1", "LR[K=300]-YOLO11x-DOTAv1", "Rk-MTL[tau=0.81]-YOLO11x-DOTAv1"],
        "fig2": ["YOLO11x-DOTAv1", "MTL[T=23]-YOLO11x-DOTAv1", "MTL[T=24]-YOLO11x-DOTAv1", "LR-MTL[T=23,lambda=0.15]-YOLO11x-DOTAv1", "LR-MTL[T=23,lambda=0.8]-YOLO11x-DOTAv1", "MLconv[R=4]-YOLO11x-DOTAv1", "LR[K=265]-YOLO11x-DOTAv1", "Rk-MTL[tau=0.83]-YOLO11x-DOTAv1"],
        "fig3": ["YOLO11x-DOTAv1", "MTL[T=60]-YOLO11x-DOTAv1", "LR-MTL[T=60,lambda=0.99]-YOLO11x-DOTAv1", "LR-MTL[T=60,lambda=0.995]-YOLO11x-DOTAv1", "MLconv[R=2]-YOLO11x-DOTAv1", "LR[K=220]-YOLO11x-DOTAv1", "Rk-MTL[tau=0.87]-YOLO11x-DOTAv1"],
        "fig4": ["YOLO11x-DOTAv1", "MTL[T=61]-YOLO11x-DOTAv1", "MLconv[R=1]-YOLO11x-DOTAv1", "LR[K=180]-YOLO11x-DOTAv1", "Rk-MTL[tau=0.90]-YOLO11x-DOTAv1"]
    }

    if '-23' in data_path:
        fig_groups = {
            "fig1": ["YOLO11x-DOTAv1-23", "MTL[T=16]-YOLO11x-DOTAv1-23", "MTL[T=17]-YOLO11x-DOTAv1-23", "LR-MTL[T=16,lambda=0.3]-YOLO11x-DOTAv1-23", "LR-MTL[T=16,lambda=0.4]-YOLO11x-DOTAv1-23", "MLconv[R=5]-YOLO11x-DOTAv1-23", "LR[K=300]-YOLO11x-DOTAv1-23", "Rk-MTL[tau=0.81]-YOLO11x-DOTAv1-23"],
            "fig2": ["YOLO11x-DOTAv1-23", "MTL[T=23]-YOLO11x-DOTAv1-23", "MTL[T=24]-YOLO11x-DOTAv1-23", "LR-MTL[T=23,lambda=0.15]-YOLO11x-DOTAv1-23", "LR-MTL[T=23,lambda=0.8]-YOLO11x-DOTAv1-23", "MLconv[R=4]-YOLO11x-DOTAv1-23", "LR[K=265]-YOLO11x-DOTAv1-23", "Rk-MTL[tau=0.83]-YOLO11x-DOTAv1-23"],
            "fig3": ["YOLO11x-DOTAv1-23", "MTL[T=60]-YOLO11x-DOTAv1-23", "LR-MTL[T=60,lambda=0.99]-YOLO11x-DOTAv1-23", "LR-MTL[T=60,lambda=0.995]-YOLO11x-DOTAv1-23", "MLconv[R=2]-YOLO11x-DOTAv1-23", "LR[K=220]-YOLO11x-DOTAv1-23", "Rk-MTL[tau=0.87]-YOLO11x-DOTAv1-23"],
            "fig4": ["YOLO11x-DOTAv1-23", "MTL[T=61]-YOLO11x-DOTAv1-23", "MLconv[R=1]-YOLO11x-DOTAv1-23", "LR[K=180]-YOLO11x-DOTAv1-23", "Rk-MTL[tau=0.90]-YOLO11x-DOTAv1-23"]
        }

    for suffix, names in fig_groups.items():
        filtered_map = {k: v for k, v in map_values_dict.items() if k in names}
        save_fig_path = save_path.replace(".png", f"_{suffix}.png")
        plot_map_over_epochs(
            epochs,
            filtered_map,
            ylabel=y_label,
            saving_path=save_fig_path,
            smooth_ratio=smooth_ratio,
            percentage_overrides=percentage_overrides,
        )
        print(f"Saved: {save_fig_path}")

def read_data_from_file(file_path):
    """
    Read epochs and mAP values from a file.

    :param file_path: Path to the file containing epochs and mAP values.
    :return: Tuple of lists (epochs, map_values).
    """
    map_values_dict = {}
    df = pd.read_csv(file_path)

    filtered_df = df[df['Step'].isin(TARGET_EPOCHS)].copy()

    if filtered_df.empty:
        print(f"Warning: None of the target epochs {TARGET_EPOCHS} were found in the data file.")
        return [], {}
    
    epochs = filtered_df['Step'].tolist()
    indices = [e-1 for e in epochs]
    epochs = filtered_df['Step'][indices].tolist()
    for column in filtered_df.columns:
        key = column.split(" ")[0].strip()
        # key = "-".join(column.split(" ")[0].strip().split("-")[0:-1])
        is_supported_rkmtl = key.startswith("Rk-MTL[")
        if column == 'Step' or column.endswith("__MIN") or column.endswith("__MAX"):
            continue
        if column not in name2params.keys() and not is_supported_rkmtl:
            print(f"Column '{column}' not found in name2params. Skipping...")
            continue
        map_values = filtered_df[column][indices].tolist()
        map_values_dict[key] = map_values
    map_values_dict = dict(sorted(map_values_dict.items(), key=lambda item: item[0]))
    return epochs, map_values_dict


if __name__ == '__main__':
    args = parse_args()
    plot_multiple_map_figures(args.data_path, args.save_path, args.smooth_ratio)
