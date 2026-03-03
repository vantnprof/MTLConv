"""
This script is used for both dataset: CIFAR-10 and DOTAv1
Note: change 2/3 for DOTAv1, and change 2/5 for CIFAR10.

"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import torch
import re
import torchvision.models as models
import torch.nn as nn

name_map = {
    "lowrank1.lowrank": "cv1.conv",
    "lowrank2.lowrank": "cv2.conv",
    "lowrank3.lowrank": "cv3.conv",
    ".lowrank": ".conv",
}


def retrieve_parameters_layer(model, data, layer_dict, normalize=False):
    """
    Compute parameter counts for each layer across epochs.

    Args:
        model: torch.nn.Module (e.g., ResNet101 or YOLO)
        data: str, dataset key for dummy input ('cifar10' or 'dotav1')
        layer_dict: dict {layer_name: list_of_values_over_epochs}
        normalize: bool, if True normalize curves so first epoch = 1.0

    Returns:
        param_dict: dict {clean_layer_name: list_of_LR-MTL_params_over_epochs}
        mtl_param_dict: dict {clean_layer_name: list_of_MTL_params_over_epochs}
    """
    model.eval()
    hooks, activations = {}, {}

    # Hook to capture input/output shapes
    def hook_fn(name):
        def fn(module, inp, out):
            activations[name] = {
                "input_shape": inp[0].shape,
                "output_shape": out.shape
            }
        return fn

    # Attach hooks to Conv2d layers
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks[name] = module.register_forward_hook(hook_fn(name))

    # Forward dummy data
    if data == 'cifar10':
        dummy = torch.randn(1, 3, 32, 32)
    elif data == 'dotav1':
        dummy = torch.randn(1, 3, 640, 640)
    else:
        raise ValueError(f"Unsupported dataset key: {data}")
    _ = model(dummy)

    # Remove hooks
    for h in hooks.values():
        h.remove()

    param_dict, mtl_param_dict = {}, {}

    for raw_col, vals in layer_dict.items():
        col = raw_col.split("h_dict.")[-1]
        col = col.replace("Resnet", "ResNet")

        m = re.search(r"(model\..+)", raw_col)
        layer_key = m.group(1) if m else col
        for old, new in name_map.items():
            layer_key = layer_key.replace(old, new)

        if layer_key not in activations:
            print(f"Warning: {layer_key} not found in model activations")
            continue

        module = dict(model.named_modules())[layer_key]

        if not hasattr(module, "in_channels") or not hasattr(module, "out_channels"):
            print(f"Skipping {layer_key} (no in/out channels)")
            continue

        in_channels = module.in_channels
        out_channels = module.out_channels
        D = activations[layer_key]["input_shape"][2]
        d = activations[layer_key]["output_shape"][2]

        lr_mtl_params = [(in_channels + out_channels) * v + 2*D*d for v in vals]
        mtl_params = [in_channels * out_channels + 2*D*d] * len(vals)

        if normalize and lr_mtl_params[0] > 0:
            lr_mtl_params = [x / lr_mtl_params[0] for x in lr_mtl_params]
            mtl_params = [x / mtl_params[0] for x in mtl_params]

        param_dict[col] = lr_mtl_params
        mtl_param_dict[col] = mtl_params

    return param_dict, mtl_param_dict


def get_arguments():
    import argparse
    parser = argparse.ArgumentParser(description="Plot MTL/LR-MTL parameters")
    parser.add_argument(
        "--file_path_full",
        type=str,
        required=True,
        help="Path to the CSV file containing the full dataset parameters",
    )
    parser.add_argument(
        "--file_path_2_5",
        type=str,
        required=True,
        help="Path to the CSV file containing the 2/5 dataset parameters",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./result/",
        help="Directory to save the generated bar plot",
    )
    return parser.parse_args()


def data_loading(file_path):
    return pd.read_csv(file_path)


def sort_layers(layer_cols):
    def parse_layer(col):
        match = re.search(r"layer(\d+)\.(\d+)\.conv(\d+)", col)
        if match:
            return (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        else:
            return (999, 999, 999)
    sorted_cols = sorted(layer_cols, key=parse_layer)
    return sorted_cols


def data_processing(df):
    layer_cols = [col for col in df.columns if "h_dict" in col and "_MAX" not in col and "_MIN" not in col]
    sorted_cols = sort_layers(layer_cols)

    epochs = df["epoch"].values

    layer_dict = {}
    for col in sorted_cols:
        layer_dict[col] = df[col].values.tolist()

    return layer_dict, epochs


def plot_bar_comparison(param_dict_full, mtl_param_dict_full, param_dict_2_5, mtl_param_dict_2_5, save_dir):
    """
    Create a grouped bar chart comparing MTL parameters, LR-MTL initialization, and LR-MTL final
    for full and 2/5 datasets.
    """

    os.makedirs(save_dir, exist_ok=True)

    # Clean layer names: remove dataset-specific prefixes
    def clean_layer_name(name):
        # Keep only the part after the last ' - '
        return name.split(' - ')[-1]

    layers_full_clean = [clean_layer_name(l) for l in param_dict_full.keys()]
    layers_2_5_clean = [clean_layer_name(l) for l in param_dict_2_5.keys()]

    # Compute intersection
    common_layers_clean = list(set(layers_full_clean) & set(layers_2_5_clean))
    common_layers_clean.sort()  # optional: sort alphabetically or numerically

    # Now map back to original keys
    full_key_map = {clean_layer_name(k): k for k in param_dict_full.keys()}
    two5_key_map = {clean_layer_name(k): k for k in param_dict_2_5.keys()}

    # Use mapped keys to access values
    mtl_params = [mtl_param_dict_full[full_key_map[l]][0] for l in common_layers_clean]
    lr_mtl_init = [param_dict_full[full_key_map[l]][0] for l in common_layers_clean]
    lr_mtl_final_full = [param_dict_full[full_key_map[l]][-1] for l in common_layers_clean]
    lr_mtl_final_2_5 = [param_dict_2_5[two5_key_map[l]][-1] for l in common_layers_clean]

    x = np.arange(len(common_layers_clean))
    # layers = list(param_dict_full.keys())
    # mtl_params = [mtl_param_dict_full[layer][0] for layer in layers]
    # lr_mtl_init = [param_dict_full[layer][0] for layer in layers]
    # lr_mtl_final_full = [param_dict_full[layer][-1] for layer in layers]
    # lr_mtl_final_2_5 = [param_dict_2_5[layer][-1] for layer in layers]

    # x = np.arange(len(layers))


    width = 0.18

    plt.figure(figsize=(max(8, len(common_layers_clean)*0.8), 4))
    plt.bar(x - 1.5*width, mtl_params, width, label='MTL', color='firebrick')
    plt.bar(x - 0.5*width, lr_mtl_init, width, label='LR-MTL Init', color='lightgreen', hatch='//', edgecolor='forestgreen')
    plt.bar(x + 0.5*width, lr_mtl_final_full, width, label='LR-MTL Final (Full training data)', color='lightgreen', hatch='\\\\', edgecolor='forestgreen')
    plt.bar(x + 1.5*width, lr_mtl_final_2_5, width, label='LR-MTL Final (2/3 Training data)', color='lightgreen', hatch='..', edgecolor='forestgreen')

    plt.xlabel(r'$t$-th MTL/LR-MTL layer', fontsize=12)
    plt.ylabel('Number of Parameters', fontsize=12)
    plt.yscale('log')
    plt.xticks(x, np.arange(1, len(common_layers_clean) + 1))
    plt.tick_params(axis='x', labelsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(save_dir, 'bar_comparison_full_vs_2_3.png')
    plt.savefig(save_path, dpi=1000, bbox_inches="tight", pad_inches=0.01)
    plt.close()

    print(f"Saved bar comparison plot → {save_path}")


if __name__ == "__main__":
    args = get_arguments()
    df_full = data_loading(args.file_path_full)
    df_2_5 = data_loading(args.file_path_2_5)

    layer_dict_full, _ = data_processing(df_full)
    layer_dict_2_5, _ = data_processing(df_2_5)

    # Dummy model for shape info
    if 'resnet' in args.file_path_full.lower():
        model = models.resnet101(weights=None)
        data_key = 'cifar10'
    elif 'yolo' in args.file_path_full.lower():
        from ultralytics import YOLO
        model = YOLO("yolo11x.pt").model
        data_key = 'dotav1'
    else:
        raise ValueError("Unsupported model in file path")

    param_dict_full, mtl_param_dict_full = retrieve_parameters_layer(model, data_key, layer_dict_full)
    param_dict_2_5, mtl_param_dict_2_5 = retrieve_parameters_layer(model, data_key, layer_dict_2_5)

    plot_bar_comparison(param_dict_full, mtl_param_dict_full, param_dict_2_5, mtl_param_dict_2_5, args.save_dir)