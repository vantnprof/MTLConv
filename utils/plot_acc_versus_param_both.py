from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import json
import argparse
import re

# --- Load configuration files (legacy lookups kept for backward compatibility) ---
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


FALLBACK_COLORS = {
    "resnet101": "#000000",
    "lr": "#FFA500",
    "mlconv": "#0000FF",
    "mtl": "#FF0000",
    "d-mtl": "#FF0000",
    "rk-mtl": "#228B22",
    "lr-mtl": "#228B22",
}

FALLBACK_MARKERS = {
    "resnet101": "*",
    "lr": "h",
    "mlconv": "<",
    "mtl": "D",
    "d-mtl": "D",
    "rk-mtl": "o",
    "lr-mtl": "v",
}

RKMTL_MARKERS_BY_TAU = {
    0.9: "v",
    0.3: "o",
    0.01: "s",
}


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Plot Acc vs Number of Parameters for two datasets")
    parser.add_argument("--data_path_full", type=str, required=True, help="Path to the CSV for the full training dataset.")
    parser.add_argument("--data_path_2_5", type=str, required=True, help="Path to the CSV for the 2/5 training dataset.")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save the combined plot.")
    return parser.parse_args()


def normalize_numeric(value):
    return str(value).replace('"', "").replace(",", "").strip()


def get_model_name(name):
    return name.split("[")[0] if "[" in name else name.split("-")[0]


def canonical_lookup_name(name):
    if name.startswith("D-MTL["):
        return name.replace("D-MTL[", "MTL[", 1)
    return name


def parse_float_from_name(pattern, name):
    match = re.search(pattern, name, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def parse_int_from_name(pattern, name):
    match = re.search(pattern, name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def is_lr_model(name_lower):
    return name_lower.startswith("lr[") and "lr-mtl" not in name_lower


def is_rkmtl_model(name_lower):
    return "rk-mtl" in name_lower or "rkmtl" in name_lower


def is_lrmtl_model(name_lower):
    return "lr-mtl" in name_lower or "lrmtl" in name_lower


def is_dmtl_model(name_lower):
    return ("d-mtl" in name_lower) or (
        "mtl" in name_lower and not is_lrmtl_model(name_lower) and not is_rkmtl_model(name_lower)
    )


def extract_sort_key(name):
    name_lower = name.lower()

    if is_lr_model(name_lower):
        k_value = parse_int_from_name(r"K=(\d+)", name)
        if k_value is not None:
            return (0, -k_value)

    elif "mlconv" in name_lower:
        r_value = parse_int_from_name(r"R=(\d+)", name)
        if r_value is not None:
            return (1, -r_value)

    elif is_dmtl_model(name_lower):
        t_value = parse_int_from_name(r"T=(\d+)", name)
        if t_value is not None:
            return (2, int(t_value))

    elif is_rkmtl_model(name_lower):
        tau_value = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", name)
        if tau_value is not None:
            return (3, -tau_value)

    elif is_lrmtl_model(name_lower):
        t_value = parse_int_from_name(r"T=(\d+)", name)
        if t_value is not None:
            return (4, int(t_value))

    return (5, name)


def resolve_num_params(name, row):
    if "num_params" in row and not pd.isna(row["num_params"]):
        return float(normalize_numeric(row["num_params"]))

    lookup_name = canonical_lookup_name(name)
    if name in name2params:
        return float(name2params[name])
    if lookup_name in name2params:
        return float(name2params[lookup_name])
    return None


def resolve_color(name):
    lookup_name = canonical_lookup_name(name)
    if name in name2color:
        return name2color[name]
    if lookup_name in name2color:
        return name2color[lookup_name]

    model_name = get_model_name(name).lower()
    return FALLBACK_COLORS.get(model_name, "#444444")


def resolve_marker(name):
    lookup_name = canonical_lookup_name(name)
    if name in name2marker:
        return name2marker[name]
    if lookup_name in name2marker:
        return name2marker[lookup_name]

    model_name = get_model_name(name).lower()
    if is_rkmtl_model(model_name):
        tau_value = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", name)
        if tau_value in RKMTL_MARKERS_BY_TAU:
            return RKMTL_MARKERS_BY_TAU[tau_value]

    return FALLBACK_MARKERS.get(model_name, "o")


def resolve_percentage(name, param_value, baseline_param):
    lookup_name = canonical_lookup_name(name)
    if name in name2k:
        return round(name2k[name] * 100, 2)
    if lookup_name in name2k:
        return round(name2k[lookup_name] * 100, 2)
    if baseline_param:
        return round((param_value / baseline_param) * 100, 2)
    return None


def format_percentage(value):
    return f"{value:.2f}"


def format_percentage_math(value):
    return f"$({format_percentage(value)}\\%)$"


def format_percentage_pair_math(value_full, value_partial):
    return f"$({format_percentage(value_full)}\\%/{format_percentage(value_partial)}\\%)$"


def compact_label_prefix(name, *, include_method=True):
    name_lower = name.lower()
    model = get_model_name(name)
    model_lower = model.lower()

    if is_lr_model(name_lower):
        method = "LR"
    elif "mlconv" in model_lower:
        method = "MLconv"
    elif is_dmtl_model(name_lower):
        method = "D-MTL"
    elif is_rkmtl_model(name_lower):
        method = "Rk-MTL"
    elif is_lrmtl_model(name_lower):
        method = "LR-MTL"
    else:
        method = model

    config = format_config_math(name)
    return " ".join(part for part in [method if include_method else "", config] if part)


def format_config_math(name):
    if "[" not in name:
        return ""

    config_text = re.search(r"\[(.*?)\]", name).group(1)
    model_lower = get_model_name(name).lower()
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
        elif key.lower() == "lambda":
            key = r"\lambda"
        config_parts.append(f"{key}\\!=\\!{value}")

    if not config_parts:
        return ""
    return "$[" + ", ".join(config_parts) + "]$"


def find_matching_rkmtl_entry(data_dict, tau_value):
    for candidate_name, candidate_values in data_dict.items():
        if not is_rkmtl_model(get_model_name(candidate_name).lower()):
            continue
        candidate_tau = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", candidate_name)
        if candidate_tau == tau_value:
            return candidate_name, candidate_values
    return None, None


def read_data_from_file(file_path):
    df = pd.read_csv(file_path)
    acc_param_dict = {}
    for _, row in df.iterrows():
        name = row["Name"].strip()
        canonical_name = canonical_lookup_name(name)
        if name in ignores or canonical_name in ignores:
            print("Skipping {}".format(name))
            continue

        param_value = resolve_num_params(name, row)
        if param_value is None:
            print("Skipping {} because parameter count could not be resolved".format(name))
            continue

        acc_param_dict[name] = {
            "param": param_value,
            "acc": float(normalize_numeric(row["best_val_accuracy"])),
        }
    return dict(sorted(acc_param_dict.items(), key=lambda item: extract_sort_key(item[0])))


def find_baseline_param(data_dict):
    for name, values in data_dict.items():
        if get_model_name(name).lower() == "resnet101":
            return values["param"]
    return None


def build_label(name, values, is_first_plot, baseline_param, baseline_param_full, baseline_param_2_5,
                acc_param_dict_full, acc_param_dict_2_5, *, include_method=True):
    model_lower = get_model_name(name).lower()
    label = compact_label_prefix(name, include_method=include_method)
    percentage = ""
    if "[" in name:
        percentage_value = resolve_percentage(name, values["param"], baseline_param)
        if percentage_value is not None:
            percentage = format_percentage_math(percentage_value)

    if "lr-mtl" in model_lower:
        if is_first_plot:
            name_full = name
            name_25 = name + "-25"
        else:
            name_full = name.replace("-25", "")
            name_25 = name
        percentage_full = resolve_percentage(name_full, values["param"], baseline_param_full)
        percentage_25 = resolve_percentage(name_25, values["param"], baseline_param_2_5)
        if percentage_full is not None and percentage_25 is not None:
            percentage = format_percentage_pair_math(percentage_full, percentage_25)
    elif is_rkmtl_model(model_lower):
        tau_value = parse_float_from_name(r"tau=([0-9]*\.?[0-9]+)", name)
        if tau_value is not None:
            full_name, full_values = find_matching_rkmtl_entry(acc_param_dict_full, tau_value)
            name_25, values_25 = find_matching_rkmtl_entry(acc_param_dict_2_5, tau_value)
            if full_name is not None and name_25 is not None:
                percentage_full = resolve_percentage(full_name, full_values["param"], baseline_param_full)
                percentage_25 = resolve_percentage(name_25, values_25["param"], baseline_param_2_5)
                if percentage_full is not None and percentage_25 is not None:
                    percentage = format_percentage_pair_math(percentage_full, percentage_25)

    return " ".join(part for part in [label, percentage] if part)


def style_axis(ax, *, show_left=True, show_bottom=True):
    grid_color = "#D0D0D0"
    spine_color = "#777777"
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.8, color=grid_color, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(show_left)
    ax.spines["bottom"].set_visible(show_bottom)
    if show_left:
        ax.spines["left"].set_color(spine_color)
        ax.spines["left"].set_linewidth(0.9)
    if show_bottom:
        ax.spines["bottom"].set_color(spine_color)
        ax.spines["bottom"].set_linewidth(0.9)


TEXT_MARKERS = {"x", "+", "1", "2", "3", "4", "|", "_"}


def scatter_style(name, label=None, *, is_baseline=False):
    marker = resolve_marker(name)
    kwargs = {
        "marker": marker,
        "color": resolve_color(name),
        "s": 140 if is_baseline else 92,
        "alpha": 0.95,
        "linewidths": 1.2 if marker in TEXT_MARKERS else 0.55,
    }
    if label is not None:
        kwargs["label"] = label
    if marker not in TEXT_MARKERS:
        kwargs["edgecolors"] = "black"
    return kwargs


def plot_combined_charts(acc_param_dict_full, acc_param_dict_2_5, y_label, saving_path):
    """Plots full-data and 2/5-data charts in one figure with a common legend."""
    fig = plt.figure(figsize=(8.6, 5.2))
    grid_spec = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 1],
        height_ratios=[3.2, 1.6],
        wspace=0.14,
        hspace=0.04,
    )
    ax_left_top = fig.add_subplot(grid_spec[0, 0])
    ax_left_bottom = fig.add_subplot(grid_spec[1, 0], sharex=ax_left_top)
    ax_right_top = fig.add_subplot(grid_spec[0, 1])
    ax_right_bottom = fig.add_subplot(grid_spec[1, 1], sharex=ax_right_top)

    scatter_to_name_map = {}
    legend_handles_for_sorting = []
    baseline_param_full = find_baseline_param(acc_param_dict_full)
    baseline_param_2_5 = find_baseline_param(acc_param_dict_2_5)

    for name, values in acc_param_dict_full.items():
        model = get_model_name(name)
        label = build_label(
            name,
            values,
            True,
            baseline_param_full,
            baseline_param_full,
            baseline_param_2_5,
            acc_param_dict_full,
            acc_param_dict_2_5,
        )
        sc = ax_left_top.scatter(
            values["param"] / 1e7,
            values["acc"],
            **scatter_style(name, label=label, is_baseline=model.lower() == "resnet101"),
        )
        ax_left_bottom.scatter(
            values["param"] / 1e7,
            values["acc"],
            **scatter_style(name, is_baseline=model.lower() == "resnet101"),
        )
        if model.lower() != "resnet101":
            legend_handles_for_sorting.append(sc)
            scatter_to_name_map[sc] = name
        else:
            ax_left_top.annotate(
                "ResNet101",
                xy=(values["param"] / 1e7, values["acc"]),
                xytext=(-8, 10),
                textcoords="offset points",
                fontsize=9.5,
                ha="right",
                va="bottom",
                fontweight="bold",
            )

    for name, values in acc_param_dict_2_5.items():
        model = get_model_name(name)
        plot_kwargs = {
            "x": values["param"] / 1e7,
            "y": values["acc"],
        }
        point_style = scatter_style(name, is_baseline=model.lower() == "resnet101")
        ax_right_top.scatter(plot_kwargs["x"], plot_kwargs["y"], **point_style)
        ax_right_bottom.scatter(plot_kwargs["x"], plot_kwargs["y"], **point_style)

        if model.lower() == "resnet101":
            ax_right_top.annotate(
                "ResNet101",
                xy=(values["param"] / 1e7, values["acc"]),
                xytext=(-8, -14),
                textcoords="offset points",
                fontsize=9.5,
                ha="right",
                va="top",
                fontweight="bold",
            )

    all_x_values = [values["param"] / 1e7 for values in acc_param_dict_full.values()] + [
        values["param"] / 1e7 for values in acc_param_dict_2_5.values()
    ]
    x_min = np.floor(min(all_x_values) * 2.0) / 2.0
    x_max = np.ceil(max(all_x_values) * 2.0) / 2.0
    x_ticks = np.arange(x_min, x_max + 0.1, 0.5)
    for ax in [ax_left_top, ax_left_bottom, ax_right_top, ax_right_bottom]:
        ax.set_xlim(x_min - 0.05, x_max + 0.05)
        ax.set_xticks(x_ticks)

    ax_left_bottom.set_xticklabels([f"{t:g}" for t in x_ticks])
    ax_right_bottom.set_xticklabels([f"{t:g}" for t in x_ticks])
    ax_left_top.tick_params(labelbottom=False)
    ax_right_top.tick_params(labelbottom=False)

    ax_left_top.set_title("(a) Full training data", fontsize=12.5, pad=4)
    ax_right_top.set_title("(b) 2/5 training data", fontsize=12.5, pad=4)
    ax_left_bottom.set_xlabel(r"Number of parameters ($\times 10^{7}$)", fontsize=11, labelpad=7)
    ax_right_bottom.set_xlabel(r"Number of parameters ($\times 10^{7}$)", fontsize=11, labelpad=7)
    fig.text(0.035, 0.61, y_label, rotation="vertical", va="center", ha="center", fontsize=11)

    ax_left_top.set_ylim(86, 87.50)
    ax_left_top.set_yticks(np.arange(86, 87.51, 0.25))
    ax_left_bottom.set_ylim(64.5, 66.0)
    ax_left_bottom.set_yticks([65, 66])

    ax_right_top.set_ylim(79, 81.0)
    ax_right_top.set_yticks(np.arange(79, 81.1, 0.5))
    ax_right_bottom.set_ylim(55, 78)
    ax_right_bottom.set_yticks([55, 60, 65, 70, 75])

    style_axis(ax_left_top, show_bottom=False)
    style_axis(ax_left_bottom)
    style_axis(ax_right_top, show_bottom=False)
    style_axis(ax_right_bottom)

    for ax in [ax_left_top, ax_left_bottom, ax_right_top, ax_right_bottom]:
        ax.tick_params(axis="both", labelsize=9.5, pad=3, width=0.8)

    ax_left_top.spines["bottom"].set_visible(False)
    ax_left_bottom.spines["top"].set_visible(False)
    ax_right_top.spines["bottom"].set_visible(False)
    ax_right_bottom.spines["top"].set_visible(False)

    # Broken-axis diagonal marks.
    def add_break_marks(ax_top, ax_bottom):
        d = 0.012
        kwargs_top = dict(transform=ax_top.transAxes, color="k", clip_on=False, linewidth=1.0)
        kwargs_bottom = dict(transform=ax_bottom.transAxes, color="k", clip_on=False, linewidth=1.0)
        ax_top.plot((-d, +d), (-d, +d), **kwargs_top)
        ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs_top)
        ax_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs_bottom)
        ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs_bottom)

    add_break_marks(ax_left_top, ax_left_bottom)
    add_break_marks(ax_right_top, ax_right_bottom)

    handles_lr, handles_mlconv, handles_dmtl, handles_rkmtl, handles_lrmtl = [], [], [], [], []

    for sc in legend_handles_for_sorting:
        name = scatter_to_name_map[sc]
        lower_model = get_model_name(name).lower()

        if is_lr_model(lower_model):
            handles_lr.append(sc)
        elif "mlconv" in lower_model:
            handles_mlconv.append(sc)
        elif is_dmtl_model(lower_model):
            handles_dmtl.append(sc)
        elif is_rkmtl_model(lower_model):
            handles_rkmtl.append(sc)
        elif is_lrmtl_model(lower_model):
            handles_lrmtl.append(sc)
        else:
            handles_lr.append(sc)

    handles_lr = sorted(handles_lr, key=lambda h: extract_sort_key(scatter_to_name_map[h]))
    handles_mlconv = sorted(handles_mlconv, key=lambda h: extract_sort_key(scatter_to_name_map[h]))
    handles_dmtl = sorted(handles_dmtl, key=lambda h: extract_sort_key(scatter_to_name_map[h]))
    handles_rkmtl = sorted(handles_rkmtl, key=lambda h: extract_sort_key(scatter_to_name_map[h]))
    handles_lrmtl = sorted(handles_lrmtl, key=lambda h: extract_sort_key(scatter_to_name_map[h]))

    groups_in_order = [handles_lr, handles_mlconv, handles_dmtl, handles_rkmtl]
    if handles_lrmtl:
        groups_in_order[-1] = groups_in_order[-1] + handles_lrmtl
    non_empty_groups = [group for group in groups_in_order if group]
    ncol = 4

    import matplotlib.patches as mpatches

    def pad_handles(handles, num_rows):
        padded = list(handles)
        if len(padded) < num_rows:
            num_to_add = num_rows - len(padded)
            for _ in range(num_to_add):
                padded.append(mpatches.Patch(color="none", label=""))
        return padded

    num_rows = max((len(group) for group in groups_in_order), default=0)
    padded_groups = [pad_handles(group, num_rows) for group in groups_in_order]
    final_handles = []
    final_labels = []
    for group in padded_groups:
        previous_model = None
        for handle in group:
            final_handles.append(handle)
            name = scatter_to_name_map.get(handle)
            if name is None:
                final_labels.append("")
                continue

            final_labels.append(
                build_label(
                    name,
                    acc_param_dict_full[name],
                    True,
                    baseline_param_full,
                    baseline_param_full,
                    baseline_param_2_5,
                    acc_param_dict_full,
                    acc_param_dict_2_5,
                )
            )

    left_margin = 0.125
    right_margin = 0.985
    top_margin = 0.91
    bottom_margin = 0.31
    legend = fig.legend(
        handles=final_handles,
        labels=final_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=ncol,
        fontsize=9.6,
        frameon=True,
        columnspacing=0.2,
        handletextpad=0.35,
        markerscale=0.92,
        labelspacing=0.52,
        borderpad=0.5,
        handleheight=0.9,
        borderaxespad=0.0,
    )
    legend.get_frame().set_edgecolor("#BDBDBD")
    legend.get_frame().set_linewidth(0.7)
    legend.get_frame().set_alpha(0.95)

    fig.subplots_adjust(left=left_margin, right=right_margin, top=top_margin, bottom=bottom_margin)
    fig.savefig(saving_path, dpi=1000, pad_inches=0.03, bbox_inches="tight")
    print(f"Combined plot saved to {saving_path}")


if __name__ == "__main__":
    args = parse_args()

    acc_param_full = read_data_from_file(args.data_path_full)
    acc_param_2_5 = read_data_from_file(args.data_path_2_5)

    y_axis_label = "Top-1 accuracy (%)"

    plot_combined_charts(acc_param_full, acc_param_2_5, y_label=y_axis_label, saving_path=args.save_path)
