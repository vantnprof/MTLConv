#import ssl
#ssl._create_default_https_context = ssl._create_unverified_context

import argparse
import csv
import torch
from torchvision import datasets, transforms
import torch.nn as nn
import torch.optim as optim
import os
import time
import wandb
import random
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.lowrank import do_cnn2lowrank
from src.mlconv import do_cnn2mlconv
from src.mtl import do_cnn2mtl
from tqdm import tqdm
from torchvision import models
import numpy as np
from utils.computation import calculate_model_multiplications, measure_cpu_inference_time
from utils.replacement_selection import (
    compute_matrix_rank_from_singular_values,
    compute_normalized_effective_rank,
    compute_rank_over_min_dim,
    load_state_dict_from_checkpoint,
    select_checkpoint_conv_layers_by_metric,
)


METHOD_CHOICES = ("auto", "vanilla", "lowrank", "mlconv", "mtl", "dmtl", "rkmtl")


def resolve_method_from_model_name(model_name_lower: str) -> str:
    if model_name_lower.startswith("rkmtl_") or "rkmtl" in model_name_lower:
        return "rkmtl"
    if model_name_lower.startswith("dmtl_") or "dmtl" in model_name_lower:
        return "dmtl"
    if model_name_lower.startswith("mtl_") or model_name_lower == "mtl":
        return "mtl"
    if model_name_lower.startswith("mlconv_") or "mlconv" in model_name_lower:
        return "mlconv"
    if model_name_lower.startswith("lowrank_") or "lowrank" in model_name_lower:
        return "lowrank"
    return "vanilla"


def resolve_training_method(model_name: str, explicit_method: str) -> str:
    if explicit_method != "auto":
        return explicit_method
    return resolve_method_from_model_name(model_name.lower())


def extract_base_model_name(model_name: str) -> str:
    lower = model_name.lower()
    for prefix in ("rkmtl_", "dmtl_", "mtl_", "mlconv_", "lowrank_"):
        if lower.startswith(prefix):
            return model_name[len(prefix):]
    return model_name


def get_replacement_mode(training_method: str) -> Optional[str]:
    if training_method in {"mtl", "dmtl", "rkmtl"}:
        return "mtl"
    if training_method == "mlconv":
        return "mlconv"
    if training_method == "lowrank":
        return "lowrank"
    return None


def is_replaceable_conv_for_mode(
    module: nn.Module,
    replacement_mode: str,
    skip_1x1_replacement: bool = False,
) -> bool:
    if not isinstance(module, nn.Conv2d):
        return False
    if skip_1x1_replacement and module.kernel_size == (1, 1):
        return False
    return True


def merge_unique_keep_order(first: List[str], second: List[str]) -> List[str]:
    merged: List[str] = []
    seen = set()
    for item in first + second:
        if item in seen:
            continue
        seen.add(item)
        merged.append(item)
    return merged


def select_last_conv_replacements(
    model: nn.Module,
    replacement_mode: str,
    count: int,
    skip_1x1_replacement: bool = False,
) -> Tuple[List[str], int]:
    if count < 0:
        raise ValueError("--T must be non-negative.")

    eligible_module_names = [
        module_name
        for module_name, module in model.named_modules()
        if is_replaceable_conv_for_mode(
            module,
            replacement_mode,
            skip_1x1_replacement=skip_1x1_replacement,
        )
    ]
    if count == 0:
        return [], len(eligible_module_names)
    return eligible_module_names[-count:], len(eligible_module_names)


def select_replacements_by_checkpoint_metric(
    model: nn.Module,
    checkpoint_path: str,
    threshold: float,
    replacement_mode: str,
    metric_name: str,
    metric_fn,
    skip_1x1_replacement: bool = False,
) -> Tuple[List[str], List[Tuple[str, float]], int, int]:
    eligible_module_names = {
        module_name
        for module_name, module in model.named_modules()
        if is_replaceable_conv_for_mode(
            module,
            replacement_mode,
            skip_1x1_replacement=skip_1x1_replacement,
        )
    }
    return select_checkpoint_conv_layers_by_metric(
        checkpoint_path=checkpoint_path,
        eligible_module_names=sorted(eligible_module_names),
        threshold=threshold,
        metric_fn=metric_fn,
        skip_1x1=skip_1x1_replacement,
    )


def select_replacements_by_rank_over_min_dim(
    model: nn.Module,
    checkpoint_path: str,
    threshold: float,
    replacement_mode: str,
    skip_1x1_replacement: bool = False,
) -> Tuple[List[str], List[Tuple[str, float]], int, int]:
    return select_replacements_by_checkpoint_metric(
        model=model,
        checkpoint_path=checkpoint_path,
        threshold=threshold,
        replacement_mode=replacement_mode,
        metric_name="rank/min-dim",
        metric_fn=compute_rank_over_min_dim,
        skip_1x1_replacement=skip_1x1_replacement,
    )


def select_replacements_by_normalized_effective_rank(
    model: nn.Module,
    checkpoint_path: str,
    threshold: float,
    replacement_mode: str,
    skip_1x1_replacement: bool = True,
) -> Tuple[List[str], List[Tuple[str, float]], int, int]:
    return select_replacements_by_checkpoint_metric(
        model=model,
        checkpoint_path=checkpoint_path,
        threshold=threshold,
        replacement_mode=replacement_mode,
        metric_name="normalized effective rank",
        metric_fn=compute_normalized_effective_rank,
        skip_1x1_replacement=skip_1x1_replacement,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    if isinstance(model, nn.DataParallel):
        return model.module
    return model


def sanitize_for_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def get_trackable_4d_weight_names(model: nn.Module) -> List[str]:
    state_dict = unwrap_model(model).state_dict()
    return sorted(
        name
        for name, tensor in state_dict.items()
        if name.endswith(".weight") and isinstance(tensor, torch.Tensor) and tensor.ndim == 4
    )


def resolve_tracked_weight_name(requested_layer: str, available_weight_names: List[str]) -> str:
    if not available_weight_names:
        raise ValueError("No 4D weight tensors were found for spectral tracking.")
    requested = requested_layer.strip().removeprefix("module.")
    if not requested:
        raise ValueError("--track_spectral_layer cannot be empty.")

    exact_candidates = [requested]
    if not requested.endswith(".weight"):
        exact_candidates.append(f"{requested}.weight")
    for candidate in exact_candidates:
        if candidate in available_weight_names:
            return candidate

    suffix_matches = [
        name
        for name in available_weight_names
        if any(name.endswith(candidate) for candidate in exact_candidates)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        preview = ", ".join(sorted(suffix_matches)[:10])
        raise ValueError(
            f"--track_spectral_layer '{requested_layer}' is ambiguous. "
            f"Matches: {preview} (showing up to 10). Please provide a full layer name."
        )

    preview = ", ".join(available_weight_names[:15])
    raise ValueError(
        f"--track_spectral_layer '{requested_layer}' not found among 4D weights. "
        f"Example available names: {preview}"
    )


def should_capture_spectral_snapshot(epoch: int, every: int) -> bool:
    return epoch in {1, 2, 3} or (epoch % every == 0)


def capture_layer_spectral_snapshot(
    model: nn.Module,
    weight_name: str,
    epoch: int,
    label: str,
) -> Dict[str, object]:
    state_dict = unwrap_model(model).state_dict()
    if weight_name not in state_dict:
        raise ValueError(f"Tracked layer '{weight_name}' is no longer present in model state_dict.")
    weight = state_dict[weight_name]
    if not isinstance(weight, torch.Tensor) or weight.ndim != 4:
        raise ValueError(
            f"Tracked layer '{weight_name}' must be a 4D weight tensor, got shape {tuple(weight.shape)}."
        )

    matrix = weight.detach().to(dtype=torch.float32, device="cpu").reshape(weight.shape[0], -1)
    matrix_rows = int(matrix.shape[0])
    matrix_cols = int(matrix.shape[1])
    m = min(matrix_rows, matrix_cols)
    singular_values = torch.linalg.svdvals(matrix) if m > 0 else torch.zeros(0, dtype=torch.float32)

    if singular_values.numel() == 0:
        normalized = torch.zeros(0, dtype=torch.float32)
        matrix_rank = 0
        smax = 0.0
        smin = 0.0
        tol = 0.0
    else:
        matrix_rank = compute_matrix_rank_from_singular_values(singular_values, matrix_rows, matrix_cols)
        smax = float(singular_values.max().item())
        smin = float(singular_values.min().item())
        eps = torch.finfo(singular_values.dtype).eps
        tol = smax * float(max(matrix_rows, matrix_cols)) * float(eps)
        normalized = singular_values / smax if smax > 0.0 else torch.zeros_like(singular_values)

    sv_count_total = int(singular_values.numel())
    sv_count_exact_zero = int((singular_values == 0).sum().item())
    sv_count_below_or_equal_tol = int((singular_values <= tol).sum().item()) if sv_count_total > 0 else 0
    rank_over_m = (float(matrix_rank) / float(m)) if m > 0 else 0.0

    return {
        "epoch": epoch,
        "label": label,
        "matrix_rows": matrix_rows,
        "matrix_cols": matrix_cols,
        "matrix_m": m,
        "matrix_rank": matrix_rank,
        "matrix_rank_over_m": rank_over_m,
        "sv_count_total": sv_count_total,
        "sv_count_exact_zero": sv_count_exact_zero,
        "sv_count_below_or_equal_tol": sv_count_below_or_equal_tol,
        "smax": smax,
        "smin": smin,
        "tol": tol,
        "normalized_singular_values_over_sigma_max": normalized.detach().cpu(),
    }


def plot_tracked_layer_spectral_history(
    snapshots: List[Dict[str, object]],
    layer_name: str,
    out_path: str,
) -> None:
    if not snapshots:
        return

    snapshots_sorted = sorted(snapshots, key=lambda row: int(row["epoch"]))
    epoch_to_snapshot = {int(row["epoch"]): row for row in snapshots_sorted}
    final_epoch = max(epoch_to_snapshot.keys())
    highlighted_epochs = [epoch for epoch in [0, 1, 2, 3, final_epoch] if epoch in epoch_to_snapshot]

    plt.figure(figsize=(11, 5.5))
    for row in snapshots_sorted:
        epoch = int(row["epoch"])
        if epoch in highlighted_epochs:
            continue
        values = row["normalized_singular_values_over_sigma_max"].tolist()
        x = list(range(1, len(values) + 1))
        plt.plot(x, values, color="#9CA3AF", linewidth=0.9, alpha=0.35)

    highlight_colors = ["#111827", "#1D4ED8", "#0EA5E9", "#10B981", "#DC2626"]
    for idx, epoch in enumerate(highlighted_epochs):
        row = epoch_to_snapshot[epoch]
        values = row["normalized_singular_values_over_sigma_max"].tolist()
        x = list(range(1, len(values) + 1))
        label = "init" if epoch == 0 else f"epoch {epoch}"
        plt.plot(
            x,
            values,
            color=highlight_colors[min(idx, len(highlight_colors) - 1)],
            linewidth=2.2,
            label=label,
        )

    plt.xlabel("Singular value index i")
    plt.ylabel("sigma_i / sigma_max")
    plt.title(f"Spectral profile over epochs - {layer_name}")
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    if highlighted_epochs:
        plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_tracked_layer_rank_history(
    snapshots: List[Dict[str, object]],
    layer_name: str,
    out_path: str,
) -> None:
    if not snapshots:
        return

    snapshots_sorted = sorted(snapshots, key=lambda row: int(row["epoch"]))
    epochs = [int(row["epoch"]) for row in snapshots_sorted]
    rank_over_m = [float(row["matrix_rank_over_m"]) for row in snapshots_sorted]
    sv_exact_zero = [int(row["sv_count_exact_zero"]) for row in snapshots_sorted]

    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax1.plot(epochs, rank_over_m, marker="o", linewidth=1.6, color="#1D4ED8")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("rank / min(Cout, Cin*kh*kw)", color="#1D4ED8")
    ax1.tick_params(axis="y", labelcolor="#1D4ED8")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(epochs, sv_exact_zero, marker="s", linewidth=1.5, color="#DC2626")
    ax2.set_ylabel("Count of exact-zero singular values", color="#DC2626")
    ax2.tick_params(axis="y", labelcolor="#DC2626")

    plt.title(f"Rank and zero-SV trajectory - {layer_name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_tracked_layer_spectral_outputs(
    snapshots: List[Dict[str, object]],
    layer_name: str,
    output_dir: str,
) -> Tuple[str, str, str, str]:
    os.makedirs(output_dir, exist_ok=True)
    safe_layer_name = sanitize_for_filename(layer_name.replace(".", "_"))

    summary_csv_path = os.path.join(output_dir, f"{safe_layer_name}_spectral_epoch_summary.csv")
    profile_csv_path = os.path.join(output_dir, f"{safe_layer_name}_spectral_profile_by_epoch.csv")
    profile_plot_path = os.path.join(output_dir, f"{safe_layer_name}_spectral_profile_over_epochs.png")
    rank_plot_path = os.path.join(output_dir, f"{safe_layer_name}_rank_and_zero_sv_over_epochs.png")

    snapshots_sorted = sorted(snapshots, key=lambda row: int(row["epoch"]))

    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "label",
                "matrix_rows",
                "matrix_cols",
                "matrix_m",
                "matrix_rank",
                "matrix_rank_over_m",
                "sv_count_total",
                "sv_count_exact_zero",
                "sv_count_below_or_equal_tol",
                "smax",
                "smin",
                "tol",
            ],
        )
        writer.writeheader()
        for row in snapshots_sorted:
            writer.writerow(
                {
                    "epoch": int(row["epoch"]),
                    "label": row["label"],
                    "matrix_rows": int(row["matrix_rows"]),
                    "matrix_cols": int(row["matrix_cols"]),
                    "matrix_m": int(row["matrix_m"]),
                    "matrix_rank": int(row["matrix_rank"]),
                    "matrix_rank_over_m": float(row["matrix_rank_over_m"]),
                    "sv_count_total": int(row["sv_count_total"]),
                    "sv_count_exact_zero": int(row["sv_count_exact_zero"]),
                    "sv_count_below_or_equal_tol": int(row["sv_count_below_or_equal_tol"]),
                    "smax": float(row["smax"]),
                    "smin": float(row["smin"]),
                    "tol": float(row["tol"]),
                }
            )

    with open(profile_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "label", "sv_index", "sigma_over_sigma_max"],
        )
        writer.writeheader()
        for row in snapshots_sorted:
            epoch = int(row["epoch"])
            label = str(row["label"])
            values = row["normalized_singular_values_over_sigma_max"].tolist()
            for idx, value in enumerate(values, start=1):
                writer.writerow(
                    {
                        "epoch": epoch,
                        "label": label,
                        "sv_index": idx,
                        "sigma_over_sigma_max": float(value),
                    }
                )

    plot_tracked_layer_spectral_history(
        snapshots=snapshots_sorted,
        layer_name=layer_name,
        out_path=profile_plot_path,
    )
    plot_tracked_layer_rank_history(
        snapshots=snapshots_sorted,
        layer_name=layer_name,
        out_path=rank_plot_path,
    )
    return summary_csv_path, profile_csv_path, profile_plot_path, rank_plot_path


def capture_spectral_snapshot_batch(
    model: nn.Module,
    weight_names: List[str],
    epoch: int,
    label: str,
) -> Dict[str, Dict[str, object]]:
    batch: Dict[str, Dict[str, object]] = {}
    for weight_name in weight_names:
        batch[weight_name] = capture_layer_spectral_snapshot(
            model=model,
            weight_name=weight_name,
            epoch=epoch,
            label=label,
        )
    return batch


def summarize_snapshot_batch(snapshot_batch: Dict[str, Dict[str, object]]) -> Dict[str, float]:
    if not snapshot_batch:
        return {
            "num_layers": 0.0,
            "mean_rank_over_m": 0.0,
            "min_rank_over_m": 0.0,
            "max_rank_over_m": 0.0,
            "layers_with_exact_zero_sv": 0.0,
            "max_exact_zero_sv_count": 0.0,
            "mean_exact_zero_sv_count": 0.0,
        }

    rank_values = np.array(
        [float(snapshot["matrix_rank_over_m"]) for snapshot in snapshot_batch.values()],
        dtype=np.float64,
    )
    zero_values = np.array(
        [float(snapshot["sv_count_exact_zero"]) for snapshot in snapshot_batch.values()],
        dtype=np.float64,
    )
    return {
        "num_layers": float(len(snapshot_batch)),
        "mean_rank_over_m": float(rank_values.mean()),
        "min_rank_over_m": float(rank_values.min()),
        "max_rank_over_m": float(rank_values.max()),
        "layers_with_exact_zero_sv": float((zero_values > 0).sum()),
        "max_exact_zero_sv_count": float(zero_values.max()),
        "mean_exact_zero_sv_count": float(zero_values.mean()),
    }


def save_all_layers_tracked_spectral_outputs(
    snapshots_by_layer: Dict[str, List[Dict[str, object]]],
    output_dir: str,
) -> Tuple[str, str, str]:
    os.makedirs(output_dir, exist_ok=True)
    per_layer_dir = os.path.join(output_dir, "per_layer")
    os.makedirs(per_layer_dir, exist_ok=True)

    summary_csv_path = os.path.join(output_dir, "all_layers_spectral_epoch_summary.csv")
    profile_csv_path = os.path.join(output_dir, "all_layers_spectral_profile_by_epoch.csv")
    artifact_index_csv_path = os.path.join(output_dir, "all_layers_spectral_artifact_index.csv")

    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "weight_name",
                "layer_name",
                "epoch",
                "label",
                "matrix_rows",
                "matrix_cols",
                "matrix_m",
                "matrix_rank",
                "matrix_rank_over_m",
                "sv_count_total",
                "sv_count_exact_zero",
                "sv_count_below_or_equal_tol",
                "smax",
                "smin",
                "tol",
            ],
        )
        writer.writeheader()
        for weight_name in sorted(snapshots_by_layer.keys()):
            layer_name = weight_name.removesuffix(".weight")
            snapshots = sorted(
                snapshots_by_layer[weight_name],
                key=lambda row: int(row["epoch"]),
            )
            for row in snapshots:
                writer.writerow(
                    {
                        "weight_name": weight_name,
                        "layer_name": layer_name,
                        "epoch": int(row["epoch"]),
                        "label": row["label"],
                        "matrix_rows": int(row["matrix_rows"]),
                        "matrix_cols": int(row["matrix_cols"]),
                        "matrix_m": int(row["matrix_m"]),
                        "matrix_rank": int(row["matrix_rank"]),
                        "matrix_rank_over_m": float(row["matrix_rank_over_m"]),
                        "sv_count_total": int(row["sv_count_total"]),
                        "sv_count_exact_zero": int(row["sv_count_exact_zero"]),
                        "sv_count_below_or_equal_tol": int(row["sv_count_below_or_equal_tol"]),
                        "smax": float(row["smax"]),
                        "smin": float(row["smin"]),
                        "tol": float(row["tol"]),
                    }
                )

    with open(profile_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "weight_name",
                "layer_name",
                "epoch",
                "label",
                "sv_index",
                "sigma_over_sigma_max",
            ],
        )
        writer.writeheader()
        for weight_name in sorted(snapshots_by_layer.keys()):
            layer_name = weight_name.removesuffix(".weight")
            snapshots = sorted(
                snapshots_by_layer[weight_name],
                key=lambda row: int(row["epoch"]),
            )
            for row in snapshots:
                values = row["normalized_singular_values_over_sigma_max"].tolist()
                for idx, value in enumerate(values, start=1):
                    writer.writerow(
                        {
                            "weight_name": weight_name,
                            "layer_name": layer_name,
                            "epoch": int(row["epoch"]),
                            "label": row["label"],
                            "sv_index": idx,
                            "sigma_over_sigma_max": float(value),
                        }
                    )

    with open(artifact_index_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "weight_name",
                "layer_name",
                "summary_csv",
                "profile_csv",
                "profile_plot",
                "rank_plot",
            ],
        )
        writer.writeheader()
        for idx, weight_name in enumerate(sorted(snapshots_by_layer.keys()), start=1):
            layer_name = weight_name.removesuffix(".weight")
            safe_name = sanitize_for_filename(layer_name.replace(".", "_"))
            layer_out_dir = os.path.join(per_layer_dir, f"{idx:03d}_{safe_name}")
            (
                layer_summary_csv,
                layer_profile_csv,
                layer_profile_plot,
                layer_rank_plot,
            ) = save_tracked_layer_spectral_outputs(
                snapshots=snapshots_by_layer[weight_name],
                layer_name=layer_name,
                output_dir=layer_out_dir,
            )
            writer.writerow(
                {
                    "weight_name": weight_name,
                    "layer_name": layer_name,
                    "summary_csv": layer_summary_csv,
                    "profile_csv": layer_profile_csv,
                    "profile_plot": layer_profile_plot,
                    "rank_plot": layer_rank_plot,
                }
            )

    return summary_csv_path, profile_csv_path, artifact_index_csv_path


def train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    requested_gpu_ids = args.gpu_ids if args.gpu_ids is not None else []
    using_data_parallel = False
    if requested_gpu_ids:
        if not torch.cuda.is_available():
            raise ValueError("--gpu_ids was provided but CUDA is not available.")
        device_count = torch.cuda.device_count()
        invalid_gpu_ids = [gpu_id for gpu_id in requested_gpu_ids if gpu_id < 0 or gpu_id >= device_count]
        if invalid_gpu_ids:
            raise ValueError(
                f"Invalid --gpu_ids {invalid_gpu_ids}. Available CUDA devices: 0..{device_count - 1}"
            )
        args.device = torch.device(f"cuda:{requested_gpu_ids[0]}")
        using_data_parallel = len(requested_gpu_ids) > 1
    else:
        args.device = torch.device(args.device)

    if args.device.type == "cuda":
        if using_data_parallel:
            gpu_names = [torch.cuda.get_device_name(gpu_id) for gpu_id in requested_gpu_ids]
            print(f"Using DataParallel on GPUs {requested_gpu_ids}: {gpu_names}")
            args.device_configuration = [torch.cuda.get_device_properties(gpu_id) for gpu_id in requested_gpu_ids]
        else:
            device_index = 0 if args.device.index is None else int(args.device.index)
            print("Using device:", torch.cuda.get_device_name(device_index))
            args.device_configuration = torch.cuda.get_device_properties(device_index)
    else:
        print("Using device: CPU")
        args.device_configuration = "CPU"
    torch.set_float32_matmul_precision('high')

    os.makedirs(os.path.join(args.output_dir, args.exp_name), exist_ok=True)
    args.saving_path = os.path.join(args.output_dir, args.exp_name + "_model.pth")
    args.best_path = os.path.join(args.output_dir, 'best_' + args.exp_name+"_model.pth")
    args.method = resolve_training_method(args.model, args.method)
    run = wandb.init(project=args.wandb_project, name=args.exp_name, config=args)

    print(
        f"Training setup: model={args.model}, method={args.method}, data={args.data}, "
        f"batch={args.batch}, epochs={args.epochs}, "
        f"lr={args.learning_rate}, weight_decay={args.weight_decay}"
    )
    if (
        "cifar" in args.data.lower()
        and "resnet" in args.model.lower()
        and args.weight_decay >= 1e-2
    ):
        print(
            "Warning: large weight decay for CIFAR ResNet can significantly reduce accuracy. "
            "Paper/legacy setting is --weight_decay 1e-5."
        )

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # Data transforms
    if 'cifar' in args.data:
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    elif 'imagenet' in args.data:
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    if args.data == "cifar10":
        train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
        val_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    elif args.data == "imagenet":
        train_dataset = datasets.ImageNet(root="./data", split='train', transform=transform)
        val_dataset = datasets.ImageNet(root="./data", split="val", transform=transform)

    indices = np.random.choice(len(train_dataset), int(args.fraction * len(train_dataset)), replace=False)
    train_dataset = torch.utils.data.Subset(train_dataset, indices)
    
    # Data loaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch, 
                                               shuffle=True, num_workers=args.num_workers)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch, 
                                             shuffle=False, num_workers=args.num_workers)
    training_method = args.method
    original_model_name = extract_base_model_name(args.model)
    if not hasattr(models, original_model_name):
        raise ValueError(f"Unsupported torchvision model '{original_model_name}'.")
    model = getattr(models, original_model_name)(num_classes=args.num_classes)

    model_name_lower = args.model.lower()
    if training_method in {"mtl", "dmtl", "rkmtl"} and "lowrank" in model_name_lower:
        raise ValueError(
            "Hybrid low-rank + MTL is not supported. "
            "Use one of: vanilla CNN, low-rank CNN, MLConv, or MTL."
        )
    if training_method in {"mtl", "dmtl", "rkmtl"} and "mlconv" in model_name_lower:
        raise ValueError(
            "Hybrid mlconv+mtl is not supported. "
            "Use one of: vanilla CNN, low-rank CNN, MLConv, or MTL."
        )

    replacement_mode = get_replacement_mode(training_method)
    effective_skip_1x1_replacement = bool(args.skip_1x1_replacement or training_method in {"dmtl", "rkmtl"})
    if args.replaces and training_method in {"dmtl", "rkmtl"}:
        raise ValueError(f"--replaces is not used for {training_method.upper()}. Use --T or --tau instead.")
    if args.T is not None and training_method != "dmtl":
        raise ValueError("--T is only supported for --method dmtl (or --model dmtl_*).")
    if args.tau is not None and training_method != "rkmtl":
        raise ValueError("--tau is only supported for --method rkmtl (or --model rkmtl_*).")
    if args.selection_checkpoint is not None and training_method != "rkmtl":
        raise ValueError(
            "--selection_checkpoint is only supported for --method rkmtl "
            "(or --model rkmtl_*)."
        )
    if training_method == "dmtl" and args.T is None:
        raise ValueError("Provide --T when using D-MTL.")
    if training_method == "rkmtl":
        if args.tau is None:
            raise ValueError("Provide --tau when using Rk-MTL.")
        if args.selection_checkpoint is None:
            raise ValueError("Provide --selection_checkpoint when using Rk-MTL.")
    if training_method == "vanilla" and any(
        value is not None and value != []
        for value in (args.T, args.tau, args.selection_checkpoint)
    ):
        raise ValueError("Vanilla training does not use --T, --tau, or --selection_checkpoint.")

    print(f"Resolved training method: {training_method}")
    if args.rank_over_min_dim_checkpoint and args.rank_over_min_dim_threshold is None:
        raise ValueError("Provide --rank_over_min_dim_threshold together with --rank_over_min_dim_checkpoint.")
    if args.rank_over_min_dim_threshold is not None and args.rank_over_min_dim_checkpoint is None:
        raise ValueError("Provide --rank_over_min_dim_checkpoint when using --rank_over_min_dim_threshold.")
    if args.rank_over_min_dim_threshold is not None and replacement_mode is None:
        raise ValueError(
            "--rank_over_min_dim_threshold is only supported for MTL/LowRank/MLConv models "
            "(use --model mtl_*/lowrank_*/mlconv_*)."
        )

    if training_method == "dmtl" and replacement_mode is not None:
        auto_replaces, eligible_count = select_last_conv_replacements(
            model=model,
            replacement_mode=replacement_mode,
            count=int(args.T),
            skip_1x1_replacement=True,
        )
        args.replaces = auto_replaces
        print(
            f"D-MTL auto-select: replacing the last {len(auto_replaces)} eligible conv layer(s) "
            f"out of {eligible_count} total eligible conv layer(s)."
        )
        for layer_name in auto_replaces:
            print(f"  - {layer_name}")
    elif training_method == "rkmtl" and replacement_mode is not None:
        auto_replaces, auto_rows, below_count, not_replaceable_count = select_replacements_by_normalized_effective_rank(
            model=model,
            checkpoint_path=args.selection_checkpoint,
            threshold=float(args.tau),
            replacement_mode=replacement_mode,
            skip_1x1_replacement=True,
        )
        args.replaces = auto_replaces
        print(
            f"Rk-MTL auto-select from checkpoint '{args.selection_checkpoint}': "
            f"{below_count} eligible conv layer(s) below tau={args.tau}."
        )
        if not_replaceable_count > 0:
            print(
                f"Skipped {not_replaceable_count} layer(s) below tau because they are not "
                f"replaceable by {replacement_mode}."
            )
        print(f"Auto-selected replaceable layers: {len(auto_rows)}")
        for layer_name, value in auto_rows:
            print(f"  - {layer_name} (normalized_effective_rank={value:.6f})")
    elif args.rank_over_min_dim_threshold is not None and replacement_mode is not None:
        auto_replaces, auto_rows, below_count, not_replaceable_count = select_replacements_by_rank_over_min_dim(
            model=model,
            checkpoint_path=args.rank_over_min_dim_checkpoint,
            threshold=args.rank_over_min_dim_threshold,
            replacement_mode=replacement_mode,
            skip_1x1_replacement=effective_skip_1x1_replacement,
        )
        args.replaces = merge_unique_keep_order(args.replaces, auto_replaces)
        print(
            f"Auto-select from checkpoint '{args.rank_over_min_dim_checkpoint}': "
            f"{below_count} conv layer(s) below threshold {args.rank_over_min_dim_threshold}."
        )
        if not_replaceable_count > 0:
            print(
                f"Skipped {not_replaceable_count} layer(s) below threshold because they are not "
                f"replaceable by {replacement_mode}."
            )
        print(f"Auto-selected replaceable layers: {len(auto_rows)}")
        for layer_name, value in auto_rows:
            print(f"  - {layer_name} (rank/min-dim={value:.6f})")

    print("Modules will be replaced: ", args.replaces)

    if replacement_mode == "mtl":
        model = do_cnn2mtl(
            model=model,
            replaces=args.replaces,
            skip_1x1_replacement=effective_skip_1x1_replacement,
        )
    elif replacement_mode == "mlconv":
        mlconv_replaces: Optional[List[str]]
        if args.replaces:
            mlconv_replaces = args.replaces
        elif args.rank_over_min_dim_threshold is not None:
            mlconv_replaces = []
        else:
            mlconv_replaces = None
        model = do_cnn2mlconv(
            model=model,
            rank=args.rank,
            replaces=mlconv_replaces,
            skip_1x1_replacement=effective_skip_1x1_replacement,
        )
    elif replacement_mode == "lowrank":
        lowrank_replaces: Optional[List[str]]
        if args.replaces:
            lowrank_replaces = args.replaces
        elif args.rank_over_min_dim_threshold is not None:
            lowrank_replaces = []
        else:
            lowrank_replaces = None
        model = do_cnn2lowrank(
            model=model,
            rank=args.rank,
            replaces=lowrank_replaces,
            skip_1x1_replacement=effective_skip_1x1_replacement,
        )

    total_computation = calculate_model_multiplications(model, input_shape=(1, 3, 32, 32))
    print("Total computation in theory: ", total_computation)

    # Measure CPU inference time
    timing_results = measure_cpu_inference_time(
        model=model,
        input_shape=(1, 3, 32, 32),
        num_runs=100,
        warmup_runs=20
    )
    print(f"Average: {timing_results['mean_ms']:.3f} ms")
    #exit(0)
    
    num_cnn_layers = sum(1 for _, module in model.named_modules() if isinstance(module, nn.Conv2d))
    print(f"Number of CNN layers in the model: {num_cnn_layers}")
    
    model.to(args.device)
    if using_data_parallel:
        model = nn.DataParallel(model, device_ids=requested_gpu_ids, output_device=requested_gpu_ids[0])
        print(f"DataParallel enabled with device_ids={requested_gpu_ids}")

    wandb.watch(model, log="all", log_freq=1, log_graph=True)

    # compute number of trainable parameters
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {model_params:,}")

    # wandb.log({"num_params": model_params})

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    tracked_weight_names: List[str] = []
    tracked_spectral_snapshots_by_layer: Dict[str, List[Dict[str, object]]] = {}
    tracking_all_layers = bool(args.track_spectral_all_layers)
    tracked_spectral_output_dir = args.spectral_track_output_dir
    if tracked_spectral_output_dir is None:
        tracked_spectral_output_dir = os.path.join(args.output_dir, args.exp_name, "spectral_tracking")

    if args.spectral_track_every <= 0:
        raise ValueError("--spectral_track_every must be a positive integer.")

    if tracking_all_layers and args.track_spectral_layer is not None:
        raise ValueError(
            "Use either --track_spectral_all_layers or --track_spectral_layer, not both."
        )

    if tracking_all_layers or args.track_spectral_layer is not None:
        available_weight_names = get_trackable_4d_weight_names(model)
        if tracking_all_layers:
            tracked_weight_names = available_weight_names
        else:
            requested_layer = args.track_spectral_layer if args.track_spectral_layer is not None else ""
            tracked_weight_names = [
                resolve_tracked_weight_name(requested_layer, available_weight_names)
            ]
        tracked_spectral_snapshots_by_layer = {
            weight_name: [] for weight_name in tracked_weight_names
        }

    if tracked_weight_names:
        if tracking_all_layers:
            print(f"Tracking spectral profile for all 4D layers: {len(tracked_weight_names)}")
            preview = ", ".join(
                name.removesuffix(".weight") for name in tracked_weight_names[:10]
            )
            print(f"Tracked layer preview (first up to 10): {preview}")
        else:
            print(f"Tracking spectral profile for layer: {tracked_weight_names[0].removesuffix('.weight')}")
        print(f"Spectral tracking output directory: {tracked_spectral_output_dir}")

        init_snapshot_batch = capture_spectral_snapshot_batch(
            model=model,
            weight_names=tracked_weight_names,
            epoch=0,
            label="init",
        )
        for weight_name, snapshot in init_snapshot_batch.items():
            tracked_spectral_snapshots_by_layer[weight_name].append(snapshot)

        init_summary = summarize_snapshot_batch(init_snapshot_batch)
        if tracking_all_layers:
            print(
                f"[Spectral track] init: layers={int(init_summary['num_layers'])}, "
                f"mean rank/min-dim={init_summary['mean_rank_over_m']:.6f}, "
                f"layers with exact-zero SV={int(init_summary['layers_with_exact_zero_sv'])}"
            )
            wandb.log(
                {
                    "epoch": 0,
                    "tracked_layers/num_layers": int(init_summary["num_layers"]),
                    "tracked_layers/mean_rank_over_min_dim": float(init_summary["mean_rank_over_m"]),
                    "tracked_layers/min_rank_over_min_dim": float(init_summary["min_rank_over_m"]),
                    "tracked_layers/max_rank_over_min_dim": float(init_summary["max_rank_over_m"]),
                    "tracked_layers/layers_with_exact_zero_sv": int(init_summary["layers_with_exact_zero_sv"]),
                    "tracked_layers/mean_exact_zero_sv_count": float(init_summary["mean_exact_zero_sv_count"]),
                    "tracked_layers/max_exact_zero_sv_count": int(init_summary["max_exact_zero_sv_count"]),
                }
            )
        else:
            only_snapshot = next(iter(init_snapshot_batch.values()))
            print(
                f"[Spectral track] init: rank/min-dim={float(only_snapshot['matrix_rank_over_m']):.6f}, "
                f"exact-zero SVs={int(only_snapshot['sv_count_exact_zero'])}/"
                f"{int(only_snapshot['sv_count_total'])}"
            )
            wandb.log(
                {
                    "epoch": 0,
                    "tracked_layer/rank_over_min_dim": float(only_snapshot["matrix_rank_over_m"]),
                    "tracked_layer/sv_count_exact_zero": int(only_snapshot["sv_count_exact_zero"]),
                    "tracked_layer/sv_count_below_or_equal_tol": int(only_snapshot["sv_count_below_or_equal_tol"]),
                    "tracked_layer/sv_count_total": int(only_snapshot["sv_count_total"]),
                }
            )

    # Training loop
    best_val_loss = float('inf')
    best_val_accuracy = 0.0
    best_model_params = model_params
    patience = int(1e2)  # You can make this an argument if you want
    epochs_no_improve = 0
    final_completed_epoch = 0

    for epoch in range(args.epochs):
        current_epoch = epoch + 1
        final_completed_epoch = current_epoch
        start_time = time.time()
        model.train()
        train_loss_accum = 0.0
        train_correct = 0
        train_total = 0
        ce_loss_mean = 0.0
        for images, labels in tqdm(train_loader):
            images, labels = images.to(args.device), labels.to(args.device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            ce_loss_mean += loss.item()

            loss.backward()
            optimizer.step()
            train_loss_accum += loss.item() * images.size(0)

            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        ce_loss_mean /= len(train_loader)

        epoch_duration = time.time() - start_time
        avg_train_loss = train_loss_accum / len(train_loader.dataset)
        train_accuracy = 100 * train_correct / train_total

        model.eval()
        val_loss_accum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader):
                images, labels = images.to(args.device), labels.to(args.device)
                outputs = model(images)
                loss = criterion(outputs, labels) 
                val_loss_accum += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_accuracy = 100 * val_correct / val_total
        val_loss = val_loss_accum / len(val_loader.dataset)

        model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model's parameters count: {model_params}")

        captured_snapshot_batch: Dict[str, Dict[str, object]] = {}
        if tracked_weight_names and should_capture_spectral_snapshot(
            current_epoch, args.spectral_track_every
        ):
            captured_snapshot_batch = capture_spectral_snapshot_batch(
                model=model,
                weight_names=tracked_weight_names,
                epoch=current_epoch,
                label=f"epoch {current_epoch}",
            )
            for weight_name, snapshot in captured_snapshot_batch.items():
                tracked_spectral_snapshots_by_layer[weight_name].append(snapshot)

            captured_summary = summarize_snapshot_batch(captured_snapshot_batch)
            if tracking_all_layers:
                print(
                    f"[Spectral track] epoch {current_epoch}: layers={int(captured_summary['num_layers'])}, "
                    f"mean rank/min-dim={captured_summary['mean_rank_over_m']:.6f}, "
                    f"layers with exact-zero SV={int(captured_summary['layers_with_exact_zero_sv'])}"
                )
            else:
                only_snapshot = next(iter(captured_snapshot_batch.values()))
                print(
                    f"[Spectral track] epoch {current_epoch}: "
                    f"rank/min-dim={float(only_snapshot['matrix_rank_over_m']):.6f}, "
                    f"exact-zero SVs={int(only_snapshot['sv_count_exact_zero'])}/"
                    f"{int(only_snapshot['sv_count_total'])}"
                )

        # Early stopping
        should_stop_early = False
        if val_accuracy > best_val_accuracy:
            epochs_no_improve = 0
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_model_params = model_params
            torch.save(unwrap_model(model).state_dict(), args.best_path)
            print(f"New best model saved to {args.best_path} - val_loss: {best_val_loss} - val_acc: {best_val_accuracy} - model_params: {best_model_params}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                should_stop_early = True

        log_payload = {
            "epoch": current_epoch,
            "ce_loss": ce_loss_mean,
            "train_loss": avg_train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "training_time": epoch_duration,
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_val_accuracy,
            "best_model_params": best_model_params,
            "model_params": model_params,
        }
        if captured_snapshot_batch:
            if tracking_all_layers:
                captured_summary = summarize_snapshot_batch(captured_snapshot_batch)
                log_payload.update(
                    {
                        "tracked_layers/num_layers": int(captured_summary["num_layers"]),
                        "tracked_layers/mean_rank_over_min_dim": float(captured_summary["mean_rank_over_m"]),
                        "tracked_layers/min_rank_over_min_dim": float(captured_summary["min_rank_over_m"]),
                        "tracked_layers/max_rank_over_min_dim": float(captured_summary["max_rank_over_m"]),
                        "tracked_layers/layers_with_exact_zero_sv": int(captured_summary["layers_with_exact_zero_sv"]),
                        "tracked_layers/mean_exact_zero_sv_count": float(captured_summary["mean_exact_zero_sv_count"]),
                        "tracked_layers/max_exact_zero_sv_count": int(captured_summary["max_exact_zero_sv_count"]),
                    }
                )
            else:
                only_snapshot = next(iter(captured_snapshot_batch.values()))
                log_payload.update(
                    {
                        "tracked_layer/rank_over_min_dim": float(only_snapshot["matrix_rank_over_m"]),
                        "tracked_layer/sv_count_exact_zero": int(only_snapshot["sv_count_exact_zero"]),
                        "tracked_layer/sv_count_below_or_equal_tol": int(only_snapshot["sv_count_below_or_equal_tol"]),
                        "tracked_layer/sv_count_total": int(only_snapshot["sv_count_total"]),
                    }
                )
        wandb.log(log_payload)

        print(f"Epoch {current_epoch}/{args.epochs} - "
              f"Train Loss: {avg_train_loss:.4f} - "
              f"Train Acc: {train_accuracy:.2f}% - "
              f"Val Loss: {val_loss:.4f} - "
              f"Val Acc: {val_accuracy:.2f}% - "
              f"Time: {epoch_duration:.2f}s"
              f"Best Val Loss: {best_val_loss:.4f} - "
              f"Best Val Acc: {best_val_accuracy:.2f}%"
              f"Best model params: {best_model_params}")

        if should_stop_early:
            print(f"Early stopping at epoch {current_epoch} (no improvement in {patience} epochs)")
            break

    need_forced_final_snapshot = (
        bool(tracked_weight_names)
        and final_completed_epoch > 0
        and any(
            (not snapshots) or int(snapshots[-1]["epoch"]) != final_completed_epoch
            for snapshots in tracked_spectral_snapshots_by_layer.values()
        )
    )
    if need_forced_final_snapshot:
        forced_final_batch = capture_spectral_snapshot_batch(
            model=model,
            weight_names=tracked_weight_names,
            epoch=final_completed_epoch,
            label=f"epoch {final_completed_epoch}",
        )
        appended_batch: Dict[str, Dict[str, object]] = {}
        for weight_name, snapshot in forced_final_batch.items():
            snapshots = tracked_spectral_snapshots_by_layer[weight_name]
            if snapshots and int(snapshots[-1]["epoch"]) == final_completed_epoch:
                continue
            snapshots.append(snapshot)
            appended_batch[weight_name] = snapshot
        if appended_batch:
            appended_summary = summarize_snapshot_batch(appended_batch)
            if tracking_all_layers:
                print(
                    f"[Spectral track] epoch {final_completed_epoch} (forced final): "
                    f"layers={int(appended_summary['num_layers'])}, "
                    f"mean rank/min-dim={appended_summary['mean_rank_over_m']:.6f}, "
                    f"layers with exact-zero SV={int(appended_summary['layers_with_exact_zero_sv'])}"
                )
            else:
                only_snapshot = next(iter(appended_batch.values()))
                print(
                    f"[Spectral track] epoch {final_completed_epoch} (forced final): "
                    f"rank/min-dim={float(only_snapshot['matrix_rank_over_m']):.6f}, "
                    f"exact-zero SVs={int(only_snapshot['sv_count_exact_zero'])}/"
                    f"{int(only_snapshot['sv_count_total'])}"
                )
    
    final_model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Final model parameters: {final_model_params}")

    if tracked_weight_names:
        if tracking_all_layers:
            (
                all_layers_summary_csv,
                all_layers_profile_csv,
                all_layers_artifact_index_csv,
            ) = save_all_layers_tracked_spectral_outputs(
                snapshots_by_layer=tracked_spectral_snapshots_by_layer,
                output_dir=tracked_spectral_output_dir,
            )
            print(f"All-layers spectral summary CSV: {all_layers_summary_csv}")
            print(f"All-layers spectral profile CSV: {all_layers_profile_csv}")
            print(f"All-layers spectral artifact index CSV: {all_layers_artifact_index_csv}")
            print(f"All-layers per-layer outputs directory: {os.path.join(tracked_spectral_output_dir, 'per_layer')}")
        else:
            tracked_weight_name = tracked_weight_names[0]
            tracked_layer_name_for_display = tracked_weight_name.removesuffix(".weight")
            (
                spectral_summary_csv,
                spectral_profile_csv,
                spectral_profile_plot,
                spectral_rank_plot,
            ) = save_tracked_layer_spectral_outputs(
                snapshots=tracked_spectral_snapshots_by_layer[tracked_weight_name],
                layer_name=tracked_layer_name_for_display,
                output_dir=tracked_spectral_output_dir,
            )
            print(f"Tracked layer spectral summary CSV: {spectral_summary_csv}")
            print(f"Tracked layer spectral profile CSV: {spectral_profile_csv}")
            print(f"Tracked layer spectral profile plot: {spectral_profile_plot}")
            print(f"Tracked layer rank/zero-SV trajectory plot: {spectral_rank_plot}")
            if os.path.exists(spectral_profile_plot):
                wandb.log({"tracked_layer/spectral_profile_over_epochs": wandb.Image(spectral_profile_plot)})
            if os.path.exists(spectral_rank_plot):
                wandb.log({"tracked_layer/rank_and_zero_sv_over_epochs": wandb.Image(spectral_rank_plot)})

    wandb.log({
        "final_model_params": final_model_params,
    })
    
    print("Training complete. \nBest validation loss:", best_val_loss)
    print("Best validation accuracy:", best_val_accuracy)    
    wandb.save(args.saving_path)
    torch.save(unwrap_model(model).state_dict(), args.saving_path)
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DNN model on Dataset")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        help=(
            "Backbone architecture or legacy combined name, e.g. resnet101, "
            "lowrank_resnet101, mlconv_resnet101, dmtl_resnet101, rkmtl_resnet101."
        ),
    )
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=METHOD_CHOICES,
        help=(
            "Training method. Use auto to infer from --model. "
            "Preferred values are: vanilla, lowrank, mlconv, dmtl, rkmtl."
        ),
    )
    parser.add_argument("--num_classes", type=int, default=10, help="Number of classes for classification")
    parser.add_argument("--batch", type=int, default=128, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs for training")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate for optimizer")
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
        help="Weight decay for optimizer (paper/legacy baseline: 1e-5).",
    )
    parser.add_argument("--data", type=str, default="./data", help="Directory for dataset")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of dataset to use for training")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of workers for data loading")
    parser.add_argument("--device", type=str, default=torch.device("cuda") if torch.cuda.is_available() else "cpu", help="Device to use for training")
    parser.add_argument("--seed", type=int, default=2505, help="Random seed for reproducibility")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save the model")
    parser.add_argument("--wandb_project", type=str, default="Asilomar2026", help="WandB project name")
    parser.add_argument("--exp_name", type=str, default="Sanity check", help="Name of the experiment")
    parser.add_argument(
        '--replaces',
        nargs='+',
        default=[],
        help='Legacy/manual layer list for mtl/lowrank/mlconv replacement.',
        required=False,
    )
    parser.add_argument("--rank", type=int, default=1, help="Rank for low-rank CNN and MLConv")
    parser.add_argument(
        "--T",
        type=int,
        default=None,
        help="For D-MTL: replace the last T eligible non-1x1 conv layers by MTL.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help=(
            "For Rk-MTL: replace eligible non-1x1 conv layers whose normalized effective rank "
            "is below tau."
        ),
    )
    parser.add_argument(
        "--selection_checkpoint",
        type=str,
        default=None,
        help="Vanilla checkpoint used to score layers for Rk-MTL selection.",
    )
    parser.add_argument(
        "--gpu_ids",
        nargs="+",
        type=int,
        default=None,
        help="CUDA GPU IDs for training. Use multiple IDs to enable DataParallel (e.g., --gpu_ids 0 1).",
    )
    parser.add_argument(
        "--rank_over_min_dim_threshold",
        type=float,
        default=None,
        help=(
            "Auto-select conv layers with rank/min-dim below this value. "
            "Requires --rank_over_min_dim_checkpoint."
        ),
    )
    parser.add_argument(
        "--rank_over_min_dim_checkpoint",
        type=str,
        default=None,
        help=(
            "Path to a trained vanilla checkpoint used to compute rank/min-dim "
            "for auto layer replacement."
        ),
    )
    parser.add_argument(
        "--skip_1x1_replacement",
        action="store_true",
        help=(
            "If set, 1x1 Conv2d layers are not replaced by MTL/MLConv/LowRank modules. "
            "This is always enforced for D-MTL and Rk-MTL."
        ),
    )
    parser.add_argument(
        "--track_spectral_layer",
        type=str,
        default=None,
        help=(
            "Track a single 4D weight tensor's normalized spectral profile (sigma_i/sigma_max) "
            "at initialization and during training epochs. Accepts names with or without '.weight'. "
            "Mutually exclusive with --track_spectral_all_layers."
        ),
    )
    parser.add_argument(
        "--track_spectral_all_layers",
        action="store_true",
        help=(
            "Track normalized spectral profiles for all 4D weight tensors at initialization "
            "and selected epochs. Mutually exclusive with --track_spectral_layer."
        ),
    )
    parser.add_argument(
        "--spectral_track_every",
        type=int,
        default=1,
        help=(
            "Capture tracked spectral snapshot every N epochs. "
            "Epochs 1, 2, and 3 are always captured when tracking is enabled."
        ),
    )
    parser.add_argument(
        "--spectral_track_output_dir",
        type=str,
        default=None,
        help=(
            "Directory for tracked spectral CSV/plots. "
            "Default: <output_dir>/<exp_name>/spectral_tracking."
        ),
    )
    # parser.add_argument("--lr_warmup_epochs", type=int, default=0, help="Epochs to warm up learning rate")
    args = parser.parse_args()

    train(args)
