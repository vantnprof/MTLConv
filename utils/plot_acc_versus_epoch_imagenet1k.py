import argparse
import os
import re

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from utils import smooth


DEFAULT_DATA_PATH = "result/imagenet1k/acc_epoch_imagenet1k.csv"
DEFAULT_SAVE_PATH = "result/imagenet1k/acc_epoch_imagenet1k.png"
DEFAULT_PARAM_DATA_PATH = "result/imagenet1k/acc_param_imagenet1k_v2.csv"

MARK_EPOCHS = [1, 20, 40, 60, 80, 90]

FIG_GROUPS = {
    "fig1": [
        "ResNet50-ImageNet1K",
        "MTL[T=5]-ResNet50-ImageNet1K",
        "MLconv[R=6]-ResNet50-ImageNet1K",
        "LR[K=298]-ResNet50-ImageNet1K",
        "Rk-MTL[tau=0.88]-ResNet50-ImageNet1K",
    ],
    "fig2": [
        "ResNet50-ImageNet1K",
        "MTL[T=15]-ResNet50-ImageNet1K",
        "MLconv[R=3]-ResNet50-ImageNet1K",
        "LR[K=250]-ResNet50-ImageNet1K",
        "Rk-MTL[tau=0.91]-ResNet50-ImageNet1K",
    ],
    "fig3": [
        "ResNet50-ImageNet1K",
        "MTL[T=45]-ResNet50-ImageNet1K",
        "MLconv[R=1]-ResNet50-ImageNet1K",
        "LR[K=209]-ResNet50-ImageNet1K",
        "Rk-MTL[tau=0.92]-ResNet50-ImageNet1K",
    ],
}

MODEL_COLORS = {
    "ResNet50": "#000000",
    "LR": "#FFA500",
    "MLconv": "#0000FF",
    "MTL": "#FF0000",
    "Rk-MTL": "#228B22",
}

MODEL_LINESTYLES = {
    "ResNet50": "solid",
    "LR": "dashdot",
    "MLconv": "dashed",
    "MTL": "dotted",
    "Rk-MTL": "solid",
}

LR_MARKERS_BY_K = {
    209: "h",
    250: "P",
    298: "X",
}

MLCONV_MARKERS_BY_R = {
    1: "<",
    3: "1",
    6: "2",
}

DMTL_MARKERS_BY_T = {
    45: "x",
    15: "D",
    5: "p",
}

RKMTL_MARKERS_BY_TAU = {
    0.92: "v",
    0.91: "o",
    0.88: "s",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot ImageNet-1K top-1 accuracy over epochs.")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH, help="Path to the ImageNet-1K epoch CSV file.")
    parser.add_argument("--save_path", type=str, default=DEFAULT_SAVE_PATH, help="Base path used to save the figure files.")
    parser.add_argument("--smooth_ratio", type=float, default=0, help="Exponential smoothing weight for plotting.")
    parser.add_argument(
        "--param_data_path",
        type=str,
        default=DEFAULT_PARAM_DATA_PATH,
        help="Optional parameter CSV used to add parameter percentages to legend labels.",
    )
    return parser.parse_args()


def normalize_name(name):
    normalized = name.strip().replace("D-MTL[", "MTL[")
    return re.sub(r",N=\d+", "", normalized)


def get_model_name(name):
    return name.split("[")[0] if "[" in name else name.split("-")[0]


def parse_int_from_name(pattern, name):
    match = re.search(pattern, name)
    return int(match.group(1)) if match else None


def parse_float_from_name(pattern, name):
    match = re.search(pattern, name)
    return float(match.group(1)) if match else None


def format_config_math(name):
    match = re.search(r"\[(.*?)\]", name)
    if match is None:
        return ""

    formatted_parts = []
    for item in match.group(1).split(","):
        item = item.strip()
        if "=" not in item:
            continue
        key, value = [part.strip() for part in item.split("=", 1)]
        if key == "tau":
            key = r"\tau"
        formatted_parts.append(f"${key}={value}$")

    if not formatted_parts:
        return ""
    return "[" + ", ".join(formatted_parts) + "]"


def load_param_ratios(param_data_path):
    if not param_data_path or not os.path.exists(param_data_path):
        return {}

    df = pd.read_csv(param_data_path)
    if "Name" not in df.columns or "num_params" not in df.columns:
        return {}

    baseline = None
    params = {}
    for _, row in df.iterrows():
        name = normalize_name(str(row["Name"]))
        if pd.isna(row["num_params"]):
            continue
        value = float(str(row["num_params"]).replace(",", "").replace('"', ""))
        params[name] = value
        if get_model_name(name) == "ResNet50":
            baseline = value

    if not baseline:
        return {}
    return {name: value / baseline for name, value in params.items()}


def build_label(name, param_ratios):
    model = get_model_name(name)
    if model == "MTL":
        model = "D-MTL"

    config = format_config_math(name)
    percentage = ""
    ratio = param_ratios.get(normalize_name(name))
    if "[" in name and ratio is not None:
        percentage = f"({ratio * 100.0:.1f}%)"

    return " ".join(part for part in [model, config, percentage] if part)


def resolve_color(name):
    return MODEL_COLORS.get(get_model_name(name), "#444444")


def resolve_linestyle(name):
    return MODEL_LINESTYLES.get(get_model_name(name), "solid")


def resolve_marker(name):
    model = get_model_name(name)
    if model == "ResNet50":
        return "*"
    if model == "LR":
        k_value = parse_int_from_name(r"K=(\d+)", name)
        return LR_MARKERS_BY_K.get(k_value, "h")
    if model == "MLconv":
        r_value = parse_int_from_name(r"R=(\d+)", name)
        return MLCONV_MARKERS_BY_R.get(r_value, "<")
    if model == "MTL":
        t_value = parse_int_from_name(r"T=(\d+)", name)
        return DMTL_MARKERS_BY_T.get(t_value, "D")
    if model == "Rk-MTL":
        tau_value = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", name)
        return RKMTL_MARKERS_BY_TAU.get(tau_value, "o")
    return "o"


def extract_plot_order(name):
    group_order = {
        "LR": 0,
        "MLconv": 1,
        "MTL": 2,
        "Rk-MTL": 3,
        "ResNet50": 4,
    }
    return group_order.get(get_model_name(name), 5)


def extract_series_name(column):
    if column == "Step" or column.endswith("__MIN") or column.endswith("__MAX"):
        return None
    if " - " not in column:
        return None
    return normalize_name(column.split(" - ", 1)[0])


def read_data_from_file(file_path):
    df = pd.read_csv(file_path)
    if "Step" not in df.columns:
        raise ValueError(f"{file_path} must contain a Step column.")

    epochs = (df["Step"].astype(int) + 1).tolist()
    acc_values_dict = {}
    for column in df.columns:
        name = extract_series_name(column)
        if not name:
            continue
        acc_values_dict[name] = pd.to_numeric(df[column], errors="coerce").tolist()

    return epochs, acc_values_dict


def plot_acc_over_epochs(epochs, acc_values_dict, ylabel, saving_path, smooth_ratio, param_ratios):
    ordered_names = sorted(acc_values_dict, key=extract_plot_order)
    fig, ax = plt.subplots(figsize=(3, 2.5))

    for name in ordered_names:
        x = np.array(epochs)
        y = np.array(acc_values_dict[name], dtype=float)
        mask = np.isin(x, MARK_EPOCHS)
        x = x[mask].tolist()
        y = y[mask].tolist()
        valid_pairs = [(epoch, value) for epoch, value in zip(x, y) if not pd.isna(value)]
        if not valid_pairs:
            continue
        x, y = zip(*valid_pairs)
        y = smooth(list(y), smooth_ratio)

        ax.plot(
            list(x),
            y,
            label=build_label(name, param_ratios),
            marker=resolve_marker(name),
            color=resolve_color(name),
            linestyle=resolve_linestyle(name),
            markersize=5,
        )

    ax.legend(loc="best", fontsize=8)
    ax.set_ylim(0, 100)
    grid_color = "grey"
    ax.grid(True, axis="x", color=grid_color)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_color)
    ax.spines["bottom"].set_color(grid_color)
    ax.set_xlabel("Epochs", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks(MARK_EPOCHS)
    ax.xaxis.set_tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(saving_path, dpi=1000, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def build_save_path(save_path, suffix):
    root, ext = os.path.splitext(save_path)
    if not ext:
        ext = ".png"
    return f"{root}_{suffix}{ext}"


def plot_multiple_acc_figures(data_path, save_path, smooth_ratio, param_data_path):
    epochs, acc_values_dict = read_data_from_file(data_path)
    param_ratios = load_param_ratios(param_data_path)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    for suffix, names in FIG_GROUPS.items():
        filtered_map = {name: acc_values_dict[name] for name in names if name in acc_values_dict}
        missing_names = [name for name in names if name not in acc_values_dict]
        if missing_names:
            print(f"{suffix}: missing columns skipped: {', '.join(missing_names)}")
        save_fig_path = build_save_path(save_path, suffix)
        plot_acc_over_epochs(
            epochs,
            filtered_map,
            ylabel="Validation accuracy (%)",
            saving_path=save_fig_path,
            smooth_ratio=smooth_ratio,
            param_ratios=param_ratios,
        )
        print(f"Saved: {save_fig_path}")


if __name__ == "__main__":
    args = parse_args()
    plot_multiple_acc_figures(args.data_path, args.save_path, args.smooth_ratio, args.param_data_path)
