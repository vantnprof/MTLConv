import argparse
import re

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


FALLBACK_COLORS = {
    "resnet50": "#000000",
    "lr": "#FFA500",
    "mlconv": "#0000FF",
    "d-mtl": "#FF0000",
    "rk-mtl": "#228B22",
}

FALLBACK_MARKERS = {
    "resnet50": "*",
    "lr": "h",
    "mlconv": "<",
    "d-mtl": "D",
    "rk-mtl": "o",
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
    parser = argparse.ArgumentParser(description="Plot ImageNet-1K accuracy vs number of parameters.")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the ImageNet-1K CSV file.")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the plot.")
    parser.add_argument(
        "--metric",
        type=str,
        default="top1",
        choices=("top1", "top5"),
        help="Accuracy metric to plot.",
    )
    return parser.parse_args()


def normalize_numeric(value):
    return str(value).replace('"', "").replace(",", "").strip()


def get_model_name(name):
    return name.split("[")[0] if "[" in name else name.split("-")[0]


def parse_int_from_name(pattern, name):
    match = re.search(pattern, name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def parse_float_from_name(pattern, name):
    match = re.search(pattern, name, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def is_lr_model(name_lower):
    return name_lower.startswith("lr[") and "lr-mtl" not in name_lower


def is_rkmtl_model(name_lower):
    return "rk-mtl" in name_lower or "rkmtl" in name_lower


def is_dmtl_model(name_lower):
    return "d-mtl" in name_lower or (
        "mtl" in name_lower and not is_rkmtl_model(name_lower) and "lr-mtl" not in name_lower
    )


def extract_sort_key(name):
    name_lower = name.lower()
    model_lower = get_model_name(name).lower()

    if model_lower == "resnet50":
        return (-1, 0)
    if is_lr_model(name_lower):
        k_value = parse_int_from_name(r"K=(\d+)", name)
        if k_value is not None:
            return (0, k_value)
    if "mlconv" in name_lower:
        r_value = parse_int_from_name(r"R=(\d+)", name)
        if r_value is not None:
            return (1, r_value)
    if is_dmtl_model(name_lower):
        t_value = parse_int_from_name(r"T=(\d+)", name)
        if t_value is not None:
            return (2, -t_value)
    if is_rkmtl_model(name_lower):
        tau_value = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", name)
        if tau_value is not None:
            return (3, -tau_value)
    return (4, name)


def resolve_num_params(row):
    if "num_params" in row and not pd.isna(row["num_params"]):
        return float(normalize_numeric(row["num_params"]))
    if "num_params_m" in row and not pd.isna(row["num_params_m"]):
        return float(normalize_numeric(row["num_params_m"])) * 1e6
    return None


def resolve_color(name):
    model_lower = get_model_name(name).lower()
    return FALLBACK_COLORS.get(model_lower, "#444444")


def resolve_marker(name):
    name_lower = name.lower()
    model_lower = get_model_name(name).lower()

    if is_lr_model(name_lower):
        k_value = parse_int_from_name(r"K=(\d+)", name)
        return LR_MARKERS_BY_K.get(k_value, FALLBACK_MARKERS["lr"])
    if "mlconv" in name_lower:
        r_value = parse_int_from_name(r"R=(\d+)", name)
        return MLCONV_MARKERS_BY_R.get(r_value, FALLBACK_MARKERS["mlconv"])
    if is_dmtl_model(name_lower):
        t_value = parse_int_from_name(r"T=(\d+)", name)
        return DMTL_MARKERS_BY_T.get(t_value, FALLBACK_MARKERS["d-mtl"])
    if is_rkmtl_model(name_lower):
        tau_value = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", name)
        return RKMTL_MARKERS_BY_TAU.get(tau_value, FALLBACK_MARKERS["rk-mtl"])
    return FALLBACK_MARKERS.get(model_lower, "o")


def format_config_math(name):
    if "[" not in name:
        return ""

    model_lower = get_model_name(name).lower()
    config_text = re.search(r"\[(.*?)\]", name).group(1)
    config_parts = []
    for item in config_text.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        key, value = [part.strip() for part in item.split("=", 1)]
        if is_rkmtl_model(model_lower) and key.lower() == "n":
            continue
        if key.lower() == "tau":
            key = r"\tau"
        config_parts.append(f"{key}\\!=\\!{value}")

    if not config_parts:
        return ""
    return "$[" + ", ".join(config_parts) + "]$"


def format_percentage(value, digits=2):
    return f"{value:.{digits}f}"


def format_percentage_math(value):
    return f"$({format_percentage(value)}\\%)$"


def method_label(name):
    name_lower = name.lower()
    model = get_model_name(name)
    model_lower = model.lower()

    if is_lr_model(name_lower):
        return "LR"
    if "mlconv" in model_lower:
        return "MLConv"
    if is_dmtl_model(name_lower):
        return "D-MTL"
    if is_rkmtl_model(name_lower):
        return "RK-MTL"
    return model


def build_label(name, values, baseline_param):
    model = method_label(name)
    config = format_config_math(name)
    percentage = ""
    if "[" in name and baseline_param:
        percentage = format_percentage_math(values["param"] / baseline_param * 100.0)

    return " ".join(part for part in (model, config, percentage) if part)


def build_compact_label(name, values, baseline_param):
    model = method_label(name)
    name_lower = name.lower()
    model_lower = get_model_name(name).lower()

    config = ""
    if is_lr_model(name_lower):
        k_value = parse_int_from_name(r"K=(\d+)", name)
        config = f"K={k_value}"
    elif "mlconv" in model_lower:
        r_value = parse_int_from_name(r"R=(\d+)", name)
        config = f"R={r_value}"
    elif is_dmtl_model(name_lower):
        t_value = parse_int_from_name(r"T=(\d+)", name)
        config = f"T={t_value}"
    elif is_rkmtl_model(name_lower):
        tau_value = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", name)
        config = r"$\tau$=" + f"{tau_value:.2f}"

    percentage = ""
    if baseline_param:
        percentage = f"({format_percentage(values['param'] / baseline_param * 100.0, digits=1)}%)"

    return " ".join(part for part in (model, config, percentage) if part)


def read_data_from_file(file_path, metric):
    df = pd.read_csv(file_path)
    acc_param_dict = {}
    for _, row in df.iterrows():
        name = row["Name"].strip()
        param_value = resolve_num_params(row)
        if param_value is None:
            print(f"Skipping {name} because parameter count could not be resolved")
            continue
        acc_param_dict[name] = {
            "param": param_value,
            "acc": float(normalize_numeric(row[metric])),
        }
    return dict(sorted(acc_param_dict.items(), key=lambda item: extract_sort_key(item[0])))


def find_baseline_param(data_dict):
    for name, values in data_dict.items():
        if get_model_name(name).lower() == "resnet50":
            return values["param"]
    return None


def style_axis(ax):
    grid_color = "#D8D8D8"
    spine_color = "#666666"
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="both", linestyle=(0, (3, 3)), linewidth=0.7, color=grid_color, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(spine_color)
    ax.spines["bottom"].set_color(spine_color)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)


def add_x_break_marks(ax_left, ax_right):
    d = 0.018
    kwargs = dict(color="#555555", clip_on=False, linewidth=0.9)

    ax_left.plot((1 - d, 1 + d), (-d, +d), transform=ax_left.transAxes, **kwargs)
    ax_right.plot((-d, +d), (-d, +d), transform=ax_right.transAxes, **kwargs)


def select_axis_for_x(x_value, x_axis_windows):
    for current_ax, x_min, x_max in x_axis_windows:
        if x_min <= x_value <= x_max:
            return current_ax
    return min(x_axis_windows, key=lambda item: min(abs(x_value - item[1]), abs(x_value - item[2])))[0]


def plot_acc_vs_params(acc_param_dict, metric, saving_path):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 6.9,
        }
    )

    fig, axes = plt.subplots(
        1,
        4,
        sharey=True,
        figsize=(5.05, 3.35),
        gridspec_kw={"width_ratios": [1.0, 1.18, 1.24, 0.68], "wspace": 0.055},
    )
    ax = axes[0]
    x_axis_windows = [
        (axes[0], 1.50, 1.58),
        (axes[1], 1.75, 1.84),
        (axes[2], 2.12, 2.22),
        (axes[3], 2.53, 2.58),
    ]
    baseline_param = find_baseline_param(acc_param_dict)
    scatter_to_name_map = {}
    legend_handles_for_sorting = []

    for name, values in acc_param_dict.items():
        model_lower = get_model_name(name).lower()
        marker = resolve_marker(name)
        x_value = values["param"] / 1e7
        label = build_compact_label(name, values, baseline_param)
        scatter_kwargs = {
            "marker": marker,
            "color": resolve_color(name),
            "s": 118 if model_lower == "resnet50" else 66,
            "label": label,
            "alpha": 0.9,
            "linewidths": 1.0,
            "zorder": 4 if model_lower == "resnet50" else 3,
        }
        if marker not in {"x", "+", "1", "2", "3", "4", "|", "_"}:
            scatter_kwargs["edgecolors"] = "black"
            scatter_kwargs["linewidths"] = 0.65

        target_ax = select_axis_for_x(x_value, x_axis_windows)
        sc = target_ax.scatter(
            x_value,
            values["acc"],
            **scatter_kwargs,
        )

        if model_lower == "resnet50":
            target_ax.annotate(
                "ResNet50",
                xy=(x_value, values["acc"]),
                xytext=(-5, 0),
                textcoords="offset points",
                fontsize=7.8,
                ha="right",
                va="center",
                fontweight="bold",
            )
        else:
            legend_handles_for_sorting.append(sc)
            scatter_to_name_map[sc] = name

    axis_ticks = [
        ([1.55], ["1.55"]),
        ([1.8], ["1.8"]),
        ([2.15, 2.2], ["2.15", "2.2"]),
        ([2.56], ["2.56"]),
    ]
    for (current_ax, x_min, x_max), (ticks, labels) in zip(x_axis_windows, axis_ticks):
        current_ax.set_xlim(x_min, x_max)
        current_ax.set_xticks(ticks)
        current_ax.set_xticklabels(labels)
    ax.set_ylabel("Top-1 accuracy (%)" if metric == "top1" else "Top-5 accuracy (%)", labelpad=5)

    if metric == "top1":
        ylim = (63.0, 77.4)
        yticks = np.arange(64, 77, 2)
    else:
        ylim = (84.4, 93.6)
        yticks = np.arange(86, 94, 2)

    for current_ax in axes:
        current_ax.set_ylim(*ylim)
        current_ax.set_yticks(yticks)
        current_ax.tick_params(axis="both", pad=3, width=0.8, length=3.5)
        style_axis(current_ax)

    for current_ax in axes[1:]:
        current_ax.spines["left"].set_visible(False)
        current_ax.tick_params(axis="y", left=False, labelleft=False)
    for left_ax, right_ax in zip(axes[:-1], axes[1:]):
        add_x_break_marks(left_ax, right_ax)
    fig.text(0.515, 0.19, r"Number of parameters ($\times 10^{7}$)", ha="center", va="center", fontsize=9.3)

    handles_lr, handles_mlconv, handles_dmtl, handles_rkmtl = [], [], [], []
    for sc in legend_handles_for_sorting:
        name = scatter_to_name_map[sc]
        name_lower = name.lower()
        model_lower = get_model_name(name).lower()
        if is_lr_model(name_lower):
            handles_lr.append(sc)
        elif "mlconv" in model_lower:
            handles_mlconv.append(sc)
        elif is_dmtl_model(name_lower):
            handles_dmtl.append(sc)
        elif is_rkmtl_model(name_lower):
            handles_rkmtl.append(sc)

    groups_in_order = [
        sorted(handles_lr, key=lambda h: extract_sort_key(scatter_to_name_map[h])),
        sorted(handles_mlconv, key=lambda h: extract_sort_key(scatter_to_name_map[h])),
        sorted(handles_dmtl, key=lambda h: extract_sort_key(scatter_to_name_map[h])),
        sorted(handles_rkmtl, key=lambda h: extract_sort_key(scatter_to_name_map[h])),
    ]
    num_rows = max((len(group) for group in groups_in_order), default=0)

    def pad_handles(handles, target_len):
        padded = list(handles)
        for _ in range(target_len - len(padded)):
            padded.append(mpatches.Patch(color="none", label=""))
        return padded

    padded_groups = [pad_handles(group, num_rows) for group in groups_in_order]
    final_handles = [handle for group in padded_groups for handle in group]
    final_labels = [handle.get_label() for handle in final_handles]

    legend = fig.legend(
        handles=final_handles,
        labels=final_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=True,
        columnspacing=0.7,
        handletextpad=0.35,
        markerscale=0.78,
        labelspacing=0.32,
        borderpad=0.36,
        handleheight=0.82,
        borderaxespad=0.0,
    )
    legend.get_frame().set_edgecolor("#BDBDBD")
    legend.get_frame().set_linewidth(0.9)
    legend.get_frame().set_alpha(0.95)

    fig.subplots_adjust(left=0.12, right=0.985, top=0.965, bottom=0.29)
    fig.savefig(saving_path, dpi=1000, pad_inches=0.025, bbox_inches="tight")
    print(f"Plot saved to {saving_path}")


if __name__ == "__main__":
    args = parse_args()
    acc_param_dict = read_data_from_file(args.data_path, args.metric)
    plot_acc_vs_params(acc_param_dict, metric=args.metric, saving_path=args.save_path)
