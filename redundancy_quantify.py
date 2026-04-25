import argparse
import csv
import math
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.resnet.resnet import resnet18, resnet34, resnet50, resnet101, resnet152


RANK_DIAGNOSTICS_FIELDNAMES = [
    "layer_index",
    "layer_name",
    "matrix_rows",
    "matrix_cols",
    "matrix_m",
    "svd_dtype",
    "smax",
    "smin",
    "min_positive_singular",
    "tol",
    "tol_over_smax",
    "smin_over_tol",
    "matrix_rank",
    "matrix_rank_over_m",
    "matrix_rank_strict_positive",
    "matrix_rank_strict_over_m",
    "rank_gap_strict_minus_tol",
    "sv_count_total",
    "sv_count_below_or_equal_tol",
    "sv_count_positive_below_or_equal_tol",
    "sv_count_exact_zero",
]


def extract_state_dict(ckpt_obj: object) -> OrderedDict:
    if isinstance(ckpt_obj, OrderedDict):
        return ckpt_obj
    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "model_state_dict", "model_state", "net"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], (dict, OrderedDict)):
                return OrderedDict(ckpt_obj[key])
        for key in ("ema", "model"):
            if key in ckpt_obj:
                inner = ckpt_obj[key]
                if hasattr(inner, "state_dict"):
                    return OrderedDict(inner.state_dict())
                if isinstance(inner, (dict, OrderedDict)):
                    return OrderedDict(inner)
        if all(isinstance(v, torch.Tensor) for v in ckpt_obj.values()):
            return OrderedDict(ckpt_obj)
    if hasattr(ckpt_obj, "state_dict"):
        return OrderedDict(ckpt_obj.state_dict())  # type: ignore[no-any-return]
    raise ValueError("Unsupported checkpoint format. Expected a state_dict-like object.")


def strip_module_prefix(state_dict: OrderedDict) -> OrderedDict:
    if not state_dict:
        return state_dict
    if all(k.startswith("module.") for k in state_dict.keys()):
        return OrderedDict((k[len("module."):], v) for k, v in state_dict.items())
    return state_dict


def load_checkpoint_object(checkpoint_path: str) -> object:
    if checkpoint_path.lower().endswith(".pt"):
        maybe_prepare_ultralytics_runtime(register_modules=False)
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        # Older torch versions do not support `weights_only`.
        return torch.load(checkpoint_path, map_location="cpu")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{checkpoint_path}' because a required module is missing: {exc}. "
            "For YOLO .pt checkpoints, make sure Ultralytics is installed in the active environment."
        ) from exc


def maybe_prepare_ultralytics_runtime(register_modules: bool) -> None:
    try:
        from evaluation_dotav1 import ensure_ultralytics_patch_shims
    except Exception:
        return

    ensure_ultralytics_patch_shims()
    if register_modules:
        try:
            from evaluation_dotav1 import register_custom_ultralytics_modules
        except Exception:
            return
        register_custom_ultralytics_modules()


def load_state_dict_and_checkpoint_object(checkpoint_path: str) -> Tuple[OrderedDict, Optional[object]]:
    first_error: Optional[Exception] = None
    try:
        checkpoint = load_checkpoint_object(checkpoint_path)
        return strip_module_prefix(extract_state_dict(checkpoint)), checkpoint
    except Exception as exc:  # noqa: BLE001
        first_error = exc

    if checkpoint_path.lower().endswith(".pt"):
        # Fallback: let Ultralytics load the model checkpoint, then extract the nn.Module state_dict.
        try:
            maybe_prepare_ultralytics_runtime(register_modules=True)
            from ultralytics import YOLO

            yolo_model = YOLO(checkpoint_path, task="detect")
            return strip_module_prefix(OrderedDict(yolo_model.model.state_dict())), None
        except Exception as yolo_exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to load state_dict from YOLO checkpoint '{checkpoint_path}'. "
                f"First error: {first_error}. Fallback error: {yolo_exc}"
            ) from yolo_exc

    assert first_error is not None
    raise first_error


def load_state_dict_from_checkpoint(checkpoint_path: str) -> OrderedDict:
    state_dict, _ = load_state_dict_and_checkpoint_object(checkpoint_path)
    return state_dict


def get_conv_weights(state_dict: OrderedDict) -> List[Tuple[str, torch.Tensor]]:
    conv_weights: List[Tuple[str, torch.Tensor]] = []
    for name, tensor in state_dict.items():
        if name.endswith(".weight") and isinstance(tensor, torch.Tensor) and tensor.ndim == 4:
            conv_weights.append((name, tensor))
    return conv_weights


def is_resnet_like_conv_layout(conv_weights: List[Tuple[str, torch.Tensor]]) -> bool:
    layer_names = {name for name, _ in conv_weights}
    return "conv1.weight" in layer_names and any(name.startswith("layer1.") for name in layer_names)


def extract_checkpoint_train_args(checkpoint_obj: Optional[object]) -> Dict[str, object]:
    if not isinstance(checkpoint_obj, dict):
        return {}
    for key in ("train_args", "args"):
        value = checkpoint_obj.get(key)
        if isinstance(value, dict):
            return value
    return {}


def resolve_hint_path(path_hint: Optional[str], checkpoint_path: str) -> Optional[str]:
    if not path_hint:
        return None
    hint = Path(path_hint).expanduser()
    checkpoint_parent = Path(checkpoint_path).resolve().parent
    candidates: List[Path] = []
    if hint.is_absolute():
        candidates.append(hint)
    else:
        candidates.extend(
            [
                (Path.cwd() / hint).resolve(),
                (checkpoint_parent / hint).resolve(),
                (checkpoint_parent.parent / hint).resolve(),
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def build_yolo_init_state_dict(
    checkpoint_path: str,
    checkpoint_obj: Optional[object],
    fallback_seed: int,
) -> Tuple[OrderedDict, str]:
    maybe_prepare_ultralytics_runtime(register_modules=True)
    from ultralytics import YOLO

    train_args = extract_checkpoint_train_args(checkpoint_obj)
    model_hint = train_args.get("model") or train_args.get("cfg")
    model_hint_str = model_hint if isinstance(model_hint, str) else None
    resolved_model_cfg = resolve_hint_path(model_hint_str, checkpoint_path)
    if resolved_model_cfg is None:
        for fallback_cfg in (
            "src/yolo11/config/yolo11x-obb.yaml",
            "src/yolo11/config/yolo11x.yaml",
        ):
            if os.path.exists(fallback_cfg):
                resolved_model_cfg = os.path.abspath(fallback_cfg)
                break
    if resolved_model_cfg is None:
        raise ValueError(
            "Could not resolve YOLO init model config from checkpoint metadata. "
            "Pass --init_checkpoint explicitly."
        )

    seed_from_ckpt = train_args.get("seed")
    used_seed = int(seed_from_ckpt) if isinstance(seed_from_ckpt, int) else int(fallback_seed)
    torch.manual_seed(used_seed)
    yolo_init = YOLO(resolved_model_cfg, task="detect")
    init_state_dict = strip_module_prefix(OrderedDict(yolo_init.model.state_dict()))
    source = f"reconstructed YOLO init ({resolved_model_cfg}, seed={used_seed})"
    return init_state_dict, source


def build_resnet_model(arch: str, num_classes: int) -> torch.nn.Module:
    builders = {
        "resnet18": resnet18,
        "resnet34": resnet34,
        "resnet50": resnet50,
        "resnet101": resnet101,
        "resnet152": resnet152,
    }
    if arch not in builders:
        supported = ", ".join(sorted(builders.keys()))
        raise ValueError(f"Unsupported --init_arch '{arch}'. Supported: {supported}")
    return builders[arch](num_classes=num_classes)


def get_conv_weight_dict(state_dict: OrderedDict) -> Dict[str, torch.Tensor]:
    return {name: tensor for name, tensor in get_conv_weights(state_dict)}


def compute_conv_parameter_rows(
    conv_weights: List[Tuple[str, torch.Tensor]],
    state_dict: OrderedDict,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx, (weight_name, weight_tensor) in enumerate(conv_weights, start=1):
        bias_name = f"{weight_name.removesuffix('.weight')}.bias"
        bias_params = 0
        if bias_name in state_dict and isinstance(state_dict[bias_name], torch.Tensor):
            bias_params = int(state_dict[bias_name].numel())
        weight_params = int(weight_tensor.numel())
        total_params = weight_params + bias_params
        rows.append(
            {
                "layer_index": idx,
                "layer_name": weight_name,
                "weight_params": weight_params,
                "bias_params": bias_params,
                "num_parameters": total_params,
            }
        )
    return rows


def compute_conv_shape_rows(conv_weights: List[Tuple[str, torch.Tensor]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx, (weight_name, weight_tensor) in enumerate(conv_weights, start=1):
        cout, cin, kh, kw = [int(x) for x in weight_tensor.shape]
        matrix_rows = cout
        matrix_cols = cin * kh * kw
        m = min(matrix_rows, matrix_cols)
        rows.append(
            {
                "layer_index": idx,
                "layer_name": weight_name,
                "cout": cout,
                "cin": cin,
                "kh": kh,
                "kw": kw,
                "matrix_rows": matrix_rows,
                "matrix_cols": matrix_cols,
                "matrix_m": m,
                "matrix_aspect_ratio_cols_over_rows": float(matrix_cols) / float(max(matrix_rows, 1)),
            }
        )
    return rows


def compute_weight_differences(
    trained_conv_weights: List[Tuple[str, torch.Tensor]],
    init_conv_weight_dict: Dict[str, torch.Tensor],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx, (name, trained_weight) in enumerate(trained_conv_weights, start=1):
        if name not in init_conv_weight_dict:
            raise ValueError(f"Layer '{name}' not found in initialization weights.")
        init_weight = init_conv_weight_dict[name]
        if trained_weight.shape != init_weight.shape:
            raise ValueError(
                f"Shape mismatch for layer '{name}': "
                f"trained={tuple(trained_weight.shape)} init={tuple(init_weight.shape)}"
            )
        trained_f = trained_weight.detach().to(dtype=torch.float32, device="cpu")
        init_f = init_weight.detach().to(dtype=torch.float32, device="cpu")
        diff = trained_f - init_f
        diff_fro = float(torch.linalg.norm(diff).item())
        init_fro = float(torch.linalg.norm(init_f).item())
        rel_diff = diff_fro / (init_fro + 1e-12)
        layer_size = int(trained_f.numel())
        normalized_distance = diff_fro / max(layer_size, 1)
        rows.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "weight_size": layer_size,
                "weight_diff_fro": diff_fro,
                "weight_diff_fro_relative_to_init": rel_diff,
                "normalized_distance": normalized_distance,
            }
        )
    return rows


def compute_rank_over_min_dim_rows_for_reference(
    trained_conv_weights: List[Tuple[str, torch.Tensor]],
    reference_conv_weight_dict: Dict[str, torch.Tensor],
) -> List[Dict[str, object]]:
    rank_diag_rows = compute_rank_diagnostics_rows_for_reference(
        trained_conv_weights=trained_conv_weights,
        reference_conv_weight_dict=reference_conv_weight_dict,
    )
    rows: List[Dict[str, object]] = []
    for row in rank_diag_rows:
        rows.append(
            {
                "layer_index": int(row["layer_index"]),
                "layer_name": row["layer_name"],
                "matrix_rank": int(row["matrix_rank"]),
                "matrix_rank_over_m": float(row["matrix_rank_over_m"]),
            }
        )
    return rows


def compute_rank_diagnostics_rows_for_reference(
    trained_conv_weights: List[Tuple[str, torch.Tensor]],
    reference_conv_weight_dict: Dict[str, torch.Tensor],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx, (name, trained_weight) in enumerate(trained_conv_weights, start=1):
        if name not in reference_conv_weight_dict:
            raise ValueError(f"Layer '{name}' not found in reference weights.")
        reference_weight = reference_conv_weight_dict[name]
        if trained_weight.shape != reference_weight.shape:
            raise ValueError(
                f"Shape mismatch for layer '{name}': "
                f"trained={tuple(trained_weight.shape)} reference={tuple(reference_weight.shape)}"
            )
        (
            _,
            _,
            _,
            _,
            _,
            _,
            rank_diag,
        ) = compute_spectral_stats_and_diagnostics(reference_weight)
        rows.append(build_rank_diagnostics_row(layer_index=idx, layer_name=name, rank_diag=rank_diag))
    return rows


def build_rank_diagnostics_row(
    layer_index: int,
    layer_name: str,
    rank_diag: Dict[str, object],
) -> Dict[str, object]:
    row = {
        "layer_index": layer_index,
        "layer_name": layer_name,
    }
    for key in RANK_DIAGNOSTICS_FIELDNAMES:
        if key in {"layer_index", "layer_name"}:
            continue
        row[key] = rank_diag[key]
    return row


def compute_matrix_rank_tolerance(
    singular_values: torch.Tensor,
    matrix_rows: int,
    matrix_cols: int,
) -> float:
    if singular_values.numel() == 0:
        return 0.0
    smax = float(singular_values.max().item())
    eps = torch.finfo(singular_values.dtype).eps
    return smax * float(max(matrix_rows, matrix_cols)) * float(eps)


def compute_matrix_rank_from_singular_values(
    singular_values: torch.Tensor,
    matrix_rows: int,
    matrix_cols: int,
) -> int:
    if singular_values.numel() == 0:
        return 0
    tol = compute_matrix_rank_tolerance(singular_values, matrix_rows, matrix_cols)
    return int((singular_values > tol).sum().item())


def compute_rank_diagnostics_from_singular_values(
    singular_values: torch.Tensor,
    matrix_rows: int,
    matrix_cols: int,
) -> Dict[str, object]:
    m = min(matrix_rows, matrix_cols)
    total_count = int(singular_values.numel())
    if total_count == 0 or m == 0:
        return {
            "matrix_rows": matrix_rows,
            "matrix_cols": matrix_cols,
            "matrix_m": m,
            "svd_dtype": str(singular_values.dtype),
            "smax": 0.0,
            "smin": 0.0,
            "min_positive_singular": 0.0,
            "tol": 0.0,
            "tol_over_smax": 0.0,
            "smin_over_tol": 0.0,
            "matrix_rank": 0,
            "matrix_rank_over_m": 0.0,
            "matrix_rank_strict_positive": 0,
            "matrix_rank_strict_over_m": 0.0,
            "rank_gap_strict_minus_tol": 0,
            "sv_count_total": total_count,
            "sv_count_below_or_equal_tol": total_count,
            "sv_count_positive_below_or_equal_tol": 0,
            "sv_count_exact_zero": total_count,
        }

    tol = compute_matrix_rank_tolerance(singular_values, matrix_rows, matrix_cols)
    positive_mask = singular_values > 0
    strict_rank = int(positive_mask.sum().item())
    tol_rank = int((singular_values > tol).sum().item())
    smax = float(singular_values.max().item())
    smin = float(singular_values.min().item())
    positive_values = singular_values[positive_mask]
    min_positive_singular = float(positive_values.min().item()) if positive_values.numel() > 0 else 0.0
    count_leq_tol = int((singular_values <= tol).sum().item())
    count_pos_leq_tol = int(((singular_values > 0) & (singular_values <= tol)).sum().item())
    count_eq_zero = int((singular_values == 0).sum().item())
    tol_over_smax = tol / smax if smax > 0.0 else 0.0
    smin_over_tol = smin / tol if tol > 0.0 else 0.0
    return {
        "matrix_rows": matrix_rows,
        "matrix_cols": matrix_cols,
        "matrix_m": m,
        "svd_dtype": str(singular_values.dtype),
        "smax": smax,
        "smin": smin,
        "min_positive_singular": min_positive_singular,
        "tol": tol,
        "tol_over_smax": tol_over_smax,
        "smin_over_tol": smin_over_tol,
        "matrix_rank": tol_rank,
        "matrix_rank_over_m": float(tol_rank) / float(m),
        "matrix_rank_strict_positive": strict_rank,
        "matrix_rank_strict_over_m": float(strict_rank) / float(m),
        "rank_gap_strict_minus_tol": strict_rank - tol_rank,
        "sv_count_total": total_count,
        "sv_count_below_or_equal_tol": count_leq_tol,
        "sv_count_positive_below_or_equal_tol": count_pos_leq_tol,
        "sv_count_exact_zero": count_eq_zero,
    }


def compute_spectral_stats_and_diagnostics(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, float, float, int, int, float, Dict[str, object]]:
    # Unfold conv kernel: (Cout, Cin, kh, kw) -> (Cout, Cin*kh*kw)
    matrix = weight.detach().to(dtype=torch.float32, device="cpu").reshape(weight.shape[0], -1)
    matrix_rows = int(matrix.shape[0])
    matrix_cols = int(matrix.shape[1])
    m = min(matrix_rows, matrix_cols)
    if m == 0:
        rank_diag = compute_rank_diagnostics_from_singular_values(
            singular_values=torch.zeros(0, dtype=matrix.dtype),
            matrix_rows=matrix_rows,
            matrix_cols=matrix_cols,
        )
        return torch.zeros(0), 0.0, 0.0, 0, 0, 0.0, rank_diag

    singular_values = torch.linalg.svdvals(matrix)
    rank_diag = compute_rank_diagnostics_from_singular_values(
        singular_values=singular_values,
        matrix_rows=matrix_rows,
        matrix_cols=matrix_cols,
    )
    matrix_rank = int(rank_diag["matrix_rank"])
    rank_over_m = float(rank_diag["matrix_rank_over_m"])
    singular_sum = float(singular_values.sum().item())
    if singular_sum <= 0.0:
        return torch.zeros_like(singular_values), 0.0, 0.0, m, matrix_rank, rank_over_m, rank_diag

    p = singular_values / singular_sum
    p = p[p > 0]
    entropy = float(-(p * torch.log(p)).sum().item())
    r_eff = math.exp(entropy)
    r_norm = r_eff / m
    return singular_values / singular_sum, r_eff, r_norm, m, matrix_rank, rank_over_m, rank_diag


def compute_spectral_stats(weight: torch.Tensor) -> Tuple[torch.Tensor, float, float, int, int, float]:
    (
        normalized_singular_values,
        r_eff,
        r_norm,
        m,
        matrix_rank,
        rank_over_m,
        _,
    ) = compute_spectral_stats_and_diagnostics(weight)
    return normalized_singular_values, r_eff, r_norm, m, matrix_rank, rank_over_m


def compute_stable_rank_from_normalized_singular_values(
    normalized_singular_values: torch.Tensor,
    m: int,
) -> Tuple[float, float]:
    if normalized_singular_values.numel() == 0 or m == 0:
        return 0.0, 0.0

    smax = float(normalized_singular_values.max().item())
    if smax <= 0.0:
        return 0.0, 0.0

    # Stable rank is scale-invariant, so normalized singular values are sufficient here.
    fro_sq = float(normalized_singular_values.pow(2).sum().item())
    stable_rank = fro_sq / (smax * smax)
    normalized_stable_rank = stable_rank / float(m)
    return stable_rank, normalized_stable_rank


def print_rank_diagnostics_summary(rows: List[Dict[str, object]], label: str) -> None:
    if not rows:
        print(f"{label} rank diagnostics: no layers found")
        return
    total = len(rows)
    tol_rank_lt_one = sum(1 for row in rows if float(row["matrix_rank_over_m"]) < 1.0)
    strict_rank_lt_one = sum(1 for row in rows if float(row["matrix_rank_strict_over_m"]) < 1.0)
    with_gap = sum(1 for row in rows if int(row["rank_gap_strict_minus_tol"]) > 0)
    with_exact_zero = sum(1 for row in rows if int(row["sv_count_exact_zero"]) > 0)
    with_pos_below_tol = sum(1 for row in rows if int(row["sv_count_positive_below_or_equal_tol"]) > 0)
    tol_values = [float(row["tol"]) for row in rows]
    print(
        f"{label} rank diagnostics summary: "
        f"layers={total}, "
        f"rank/m<1 (tol)={tol_rank_lt_one}, "
        f"rank/m<1 (strict>0)={strict_rank_lt_one}, "
        f"strict-vs-tol gap layers={with_gap}, "
        f"layers with exact-zero SVs={with_exact_zero}, "
        f"layers with positive SV<=tol={with_pos_below_tol}, "
        f"tol range=[{min(tol_values):.3e}, {max(tol_values):.3e}]"
    )


def print_layer_tolerances(rows: List[Dict[str, object]], label: str) -> None:
    if not rows:
        print(f"{label} per-layer tolerance: no layers found")
        return
    print(f"{label} per-layer tolerance (tol) used for numerical rank:")
    print("  rank definition: count(sigma > tol)")
    for row in rows:
        print(
            f"  - layer_index={int(row['layer_index'])}, "
            f"layer_name={row['layer_name']}, "
            f"tol={float(row['tol']):.6e}, "
            f"smin={float(row['smin']):.6e}, "
            f"smax={float(row['smax']):.6e}, "
            f"rank_over_m={float(row['matrix_rank_over_m']):.6f}, "
            f"strict_rank_over_m={float(row['matrix_rank_strict_over_m']):.6f}"
        )


def find_layers_below_rank_over_min_dim_threshold(
    rows: List[Dict[str, object]],
    threshold: float,
) -> List[Dict[str, object]]:
    return [row for row in rows if float(row["matrix_rank_over_m"]) < threshold]


def write_csv(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(
    layer_indices: List[int],
    values: List[float],
    y_label: str,
    title: str,
    out_path: str,
    y_scale: str = "linear",
    x_label: str = "Layer index",
    figsize: Tuple[float, float] = (12, 5),
    dpi: int = 200,
    tight_layout_pad: float = 1.08,
    bbox_inches: Optional[str] = None,
    pad_inches: float = 0.1,
    x_ticks: Optional[List[int]] = None,
    x_padding: float = 0.0,
) -> None:
    plt.figure(figsize=figsize)
    plt.plot(layer_indices, values, marker="o", linewidth=1.5, markersize=3)
    if layer_indices:
        plt.xlim(min(layer_indices) - x_padding, max(layer_indices) + x_padding)
    if x_ticks:
        plt.xticks(x_ticks)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    if title:
        plt.title(title)
    plt.yscale(y_scale)
    plt.grid(True, alpha=0.3)
    plt.tight_layout(pad=tight_layout_pad)
    plt.savefig(out_path, dpi=dpi, bbox_inches=bbox_inches, pad_inches=pad_inches)
    plt.close()


def plot_weight_dimensions(shape_rows: List[Dict[str, object]], out_path: str) -> None:
    if not shape_rows:
        return
    x = [int(row["layer_index"]) for row in shape_rows]
    cout = [float(row["cout"]) for row in shape_rows]
    cin = [float(row["cin"]) for row in shape_rows]
    kh = [float(row["kh"]) for row in shape_rows]
    kw = [float(row["kw"]) for row in shape_rows]

    plt.figure(figsize=(12, 5))
    plt.plot(x, cout, marker="o", linewidth=1.5, markersize=2, label="Cout")
    plt.plot(x, cin, marker="o", linewidth=1.5, markersize=2, label="Cin")
    plt.plot(x, kh, marker="o", linewidth=1.5, markersize=2, label="kh")
    plt.plot(x, kw, marker="o", linewidth=1.5, markersize=2, label="kw")
    plt.xlabel("Layer index")
    plt.ylabel("Dimension size")
    plt.title("Convolution Weight Dimensions per Layer")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_single_weight_dimension(
    shape_rows: List[Dict[str, object]],
    key: str,
    y_label: str,
    title: str,
    out_path: str,
) -> None:
    if not shape_rows:
        return
    x = [int(row["layer_index"]) for row in shape_rows]
    y = [float(row[key]) for row in shape_rows]
    plt.figure(figsize=(12, 5))
    plt.plot(x, y, marker="o", linewidth=1.5, markersize=2)
    plt.xlabel("Layer index")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def sanitize_for_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def infer_normalized_effective_rank_title(checkpoint_path: str) -> str:
    checkpoint_name = Path(checkpoint_path).name.lower()
    if "dotav1-23" in checkpoint_name:
        return "b) 2/3 training data"

    two_fifths_markers = (
        "cifar10-25",
        "2of5",
        "2-5",
        "2_5",
        "2/5",
        "fraction0.4",
        "fraction-0.4",
        "fraction_0.4",
        "40pct",
        "40percent",
    )
    if any(marker in checkpoint_name for marker in two_fifths_markers):
        return "b) 2/5 training data"
    return "a) Full training data"


def build_layer_index_ticks(layer_indices: List[int], step: int = 20) -> List[int]:
    if not layer_indices:
        return []
    start = min(layer_indices)
    end = max(layer_indices)
    ticks = [start]
    next_tick = ((start // step) + 1) * step
    while next_tick <= end:
        ticks.append(next_tick)
        next_tick += step
    return ticks


def build_fig12_series(
    model_tag: str,
    state_dict: OrderedDict,
    rows_norm: List[Dict[str, object]],
) -> Tuple[List[int], List[float], Optional[List[int]], str]:
    """Return display indices/values for the compact normalized effective-rank figure."""
    lower_tag = model_tag.lower()
    if "resnet50" in lower_tag and "imagenet" in lower_tag:
        bottleneck_conv_rows = [
            row
            for row in rows_norm
            if str(row["layer_name"]).startswith("layer")
            and "downsample.0.weight" not in str(row["layer_name"])
        ]
        if len(bottleneck_conv_rows) == 48:
            layer_indices = list(range(1, 49))
            values = [float(row["normalized_effective_rank"]) for row in bottleneck_conv_rows]
            return layer_indices, values, [1, 10, 20, 30, 40, 48], ""
        return (
            [int(row["layer_index"]) for row in rows_norm],
            [float(row["normalized_effective_rank"]) for row in rows_norm],
            [1, 10, 20, 30, 40, 48],
            "",
        )

    layer_indices = [int(row["layer_index"]) for row in rows_norm]
    values = [float(row["normalized_effective_rank"]) for row in rows_norm]
    return layer_indices, values, build_layer_index_ticks(layer_indices), infer_normalized_effective_rank_title(model_tag)


def plot_spectral_profile(
    normalized_singular_values: torch.Tensor,
    layer_index: int,
    layer_name: str,
    out_path: str,
) -> None:
    values = normalized_singular_values.detach().cpu().tolist()
    x = list(range(1, len(values) + 1))
    plt.figure(figsize=(10, 4.5))
    plt.bar(x, values, width=0.9)
    plt.xlabel("Singular value index")
    plt.ylabel("Normalized singular value")
    plt.title(f"Layer {layer_index}: {layer_name}")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_image_paths(image_dir: str) -> List[str]:
    root = Path(image_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Expected a directory of images, got: {root}")
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return [str(p) for p in sorted(files)]


def read_image_list_file(list_path: str) -> List[str]:
    list_file = Path(list_path).expanduser().resolve()
    if not list_file.exists():
        raise FileNotFoundError(f"Image list file does not exist: {list_file}")
    base_dir = list_file.parent
    image_paths: List[str] = []
    with open(list_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = Path(line)
            if not p.is_absolute():
                p = (base_dir / p).resolve()
            if p.exists() and p.is_file():
                image_paths.append(str(p))
    return image_paths


def resolve_data_yaml_path(
    activation_data: Optional[str],
    checkpoint_obj: Optional[object],
    checkpoint_path: str,
) -> Optional[str]:
    if activation_data and activation_data.lower().endswith((".yaml", ".yml")):
        candidate = Path(activation_data).expanduser()
        if candidate.exists():
            return str(candidate.resolve())
        candidate2 = resolve_hint_path(activation_data, checkpoint_path)
        if candidate2 is not None:
            return candidate2
        return None

    train_args = extract_checkpoint_train_args(checkpoint_obj)
    data_hint = train_args.get("data")
    if isinstance(data_hint, str):
        return resolve_hint_path(data_hint, checkpoint_path)
    return None


def resolve_split_entry_paths(
    split_entry: object,
    root_dir: Path,
    yaml_dir: Path,
) -> List[str]:
    if split_entry is None:
        return []
    entries: List[object]
    if isinstance(split_entry, list):
        entries = split_entry
    else:
        entries = [split_entry]

    out: List[str] = []
    for entry in entries:
        if not isinstance(entry, str):
            continue
        p = Path(entry)
        candidates: List[Path] = []
        if p.is_absolute():
            candidates.append(p)
        else:
            if str(root_dir):
                candidates.append((root_dir / p).resolve())
            candidates.append((yaml_dir / p).resolve())
            candidates.append((Path.cwd() / p).resolve())
        resolved = None
        for candidate in candidates:
            if candidate.exists():
                resolved = candidate
                break
        if resolved is None:
            continue
        if resolved.is_dir():
            out.extend(list_image_paths(str(resolved)))
        elif resolved.is_file() and resolved.suffix.lower() == ".txt":
            out.extend(read_image_list_file(str(resolved)))
        elif resolved.is_file() and resolved.suffix.lower() in IMAGE_EXTENSIONS:
            out.append(str(resolved))
    return out


def image_paths_from_yolo_data_yaml(
    data_yaml_path: str,
    split: str,
) -> List[str]:
    try:
        import yaml
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("PyYAML is required to parse YOLO data yaml.") from exc

    yaml_path = Path(data_yaml_path).expanduser().resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"YOLO data yaml not found: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f) or {}

    root_entry = data_cfg.get("path")
    root_dir = Path(root_entry).expanduser() if isinstance(root_entry, str) else Path("")
    if root_entry and not root_dir.is_absolute():
        root_dir = (yaml_path.parent / root_dir).resolve()
    elif root_entry:
        root_dir = root_dir.resolve()

    split_entry = data_cfg.get(split, None)
    if split_entry is None:
        split_entry = data_cfg.get("val", None)
    return resolve_split_entry_paths(split_entry=split_entry, root_dir=root_dir, yaml_dir=yaml_path.parent)


def load_image_as_tensor(
    image_path: str,
    imgsz: int,
    mean: Optional[Tuple[float, float, float]] = None,
    std: Optional[Tuple[float, float, float]] = None,
) -> torch.Tensor:
    try:
        from PIL import Image
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("Pillow is required to load activation images.") from exc

    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img = img.resize((imgsz, imgsz))
        arr = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    if mean is not None and std is not None:
        mean_t = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
        std_t = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
        tensor = (tensor - mean_t) / std_t
    return tensor


def build_batches_from_image_paths(
    image_paths: List[str],
    max_samples: int,
    batch_size: int,
    imgsz: int,
    mean: Optional[Tuple[float, float, float]] = None,
    std: Optional[Tuple[float, float, float]] = None,
) -> List[torch.Tensor]:
    if max_samples <= 0:
        return []
    trimmed_paths = image_paths[:max_samples]
    batches: List[torch.Tensor] = []
    current: List[torch.Tensor] = []
    for path in trimmed_paths:
        current.append(load_image_as_tensor(path, imgsz=imgsz, mean=mean, std=std))
        if len(current) == batch_size:
            batches.append(torch.stack(current, dim=0))
            current = []
    if current:
        batches.append(torch.stack(current, dim=0))
    return batches


def build_cifar10_activation_batches(
    data_root: str,
    max_samples: int,
    batch_size: int,
    num_workers: int,
) -> List[torch.Tensor]:
    try:
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "torchvision is required for CIFAR10 activation analysis. "
            "Install torchvision or pass --activation_data as an image directory."
        ) from exc

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    batches: List[torch.Tensor] = []
    seen = 0
    for images, _ in loader:
        remaining = max_samples - seen
        if remaining <= 0:
            break
        if images.shape[0] > remaining:
            images = images[:remaining]
        batches.append(images.cpu())
        seen += int(images.shape[0])
    return batches


def infer_activation_imgsz(
    requested_imgsz: int,
    resnet_like_layout: bool,
    checkpoint_obj: Optional[object],
) -> int:
    if requested_imgsz > 0:
        return requested_imgsz
    if resnet_like_layout:
        return 32
    train_args = extract_checkpoint_train_args(checkpoint_obj)
    imgsz = train_args.get("imgsz")
    if isinstance(imgsz, int) and imgsz > 0:
        return imgsz
    return 640


def build_activation_input_batches(
    checkpoint_path: str,
    checkpoint_obj: Optional[object],
    resnet_like_layout: bool,
    activation_data: Optional[str],
    activation_split: str,
    max_samples: int,
    batch_size: int,
    num_workers: int,
    imgsz: int,
    cifar_data_root: str,
) -> List[torch.Tensor]:
    if max_samples <= 0:
        return []
    if resnet_like_layout and activation_data is None:
        return build_cifar10_activation_batches(
            data_root=cifar_data_root,
            max_samples=max_samples,
            batch_size=batch_size,
            num_workers=num_workers,
        )

    if activation_data and activation_data.lower().endswith((".yaml", ".yml")):
        image_paths = image_paths_from_yolo_data_yaml(activation_data, activation_split)
    elif activation_data and activation_data.lower().endswith(".txt"):
        image_paths = read_image_list_file(activation_data)
    elif activation_data:
        image_paths = list_image_paths(activation_data)
    else:
        data_yaml = resolve_data_yaml_path(None, checkpoint_obj, checkpoint_path)
        if data_yaml is None:
            raise RuntimeError(
                "Could not infer activation data source. "
                "Pass --activation_data (image dir, txt list, or data yaml)."
            )
        image_paths = image_paths_from_yolo_data_yaml(data_yaml, activation_split)

    if not image_paths:
        raise RuntimeError("No activation images found for the requested data source.")
    mean = (0.4914, 0.4822, 0.4465) if resnet_like_layout else None
    std = (0.2023, 0.1994, 0.2010) if resnet_like_layout else None
    return build_batches_from_image_paths(
        image_paths=image_paths,
        max_samples=max_samples,
        batch_size=batch_size,
        imgsz=imgsz,
        mean=mean,
        std=std,
    )


def build_model_for_activation_analysis(
    checkpoint_path: str,
    state_dict: OrderedDict,
    resnet_like_layout: bool,
    resnet_arch: str,
    num_classes: int,
) -> torch.nn.Module:
    if resnet_like_layout:
        model = build_resnet_model(resnet_arch, num_classes)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    if checkpoint_path.lower().endswith(".pt"):
        maybe_prepare_ultralytics_runtime(register_modules=True)
        from ultralytics import YOLO

        yolo_model = YOLO(checkpoint_path, task="detect")
        yolo_model.model.eval()
        return yolo_model.model

    raise RuntimeError(
        "Could not build activation model for this checkpoint. "
        "Use a ResNet-style .pth or a YOLO .pt checkpoint."
    )


def compute_activation_effective_rank(activation_matrix: torch.Tensor) -> Tuple[float, float, int]:
    if activation_matrix.ndim != 2:
        raise ValueError(f"Expected 2D activation matrix, got shape={tuple(activation_matrix.shape)}")
    m = min(activation_matrix.shape[0], activation_matrix.shape[1])
    if m == 0:
        return 0.0, 0.0, 0

    centered = activation_matrix - activation_matrix.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    energy = singular_values.pow(2)
    energy_sum = float(energy.sum().item())
    if energy_sum <= 0.0:
        return 0.0, 0.0, m
    q = energy / energy_sum
    q = q[q > 0]
    entropy = float(-(q * torch.log(q)).sum().item())
    r_eff = math.exp(entropy)
    r_norm = r_eff / m
    return r_eff, r_norm, m


@torch.no_grad()
def compute_data_dependent_activation_ranks(
    model: torch.nn.Module,
    conv_layer_names: List[str],
    activation_batches: List[torch.Tensor],
    max_samples: int,
    device: torch.device,
) -> List[Dict[str, object]]:
    module_dict = dict(model.named_modules())
    rows: List[Dict[str, object]] = []

    for layer_index, layer_name in enumerate(conv_layer_names, start=1):
        module = module_dict.get(layer_name, None)
        if not isinstance(module, torch.nn.Conv2d):
            continue

        captured: List[torch.Tensor] = []
        seen = 0

        def hook_fn(_module: torch.nn.Module, _inputs: Tuple[torch.Tensor], output: object) -> None:
            nonlocal seen
            tensor_out = output
            if isinstance(tensor_out, (tuple, list)):
                if not tensor_out:
                    return
                tensor_out = tensor_out[0]
            if not torch.is_tensor(tensor_out):
                return
            flat = tensor_out.detach().to(dtype=torch.float32, device="cpu")
            if flat.ndim == 1:
                flat = flat.unsqueeze(0)
            flat = flat.reshape(flat.shape[0], -1)
            remaining = max_samples - seen
            if remaining <= 0:
                return
            if flat.shape[0] > remaining:
                flat = flat[:remaining]
            captured.append(flat)
            seen += int(flat.shape[0])

        handle = module.register_forward_hook(hook_fn)
        for batch in activation_batches:
            if seen >= max_samples:
                break
            _ = model(batch.to(device))
        handle.remove()

        if not captured:
            continue
        activation_matrix = torch.cat(captured, dim=0)
        r_eff, r_norm, m = compute_activation_effective_rank(activation_matrix)
        rows.append(
            {
                "layer_index": layer_index,
                "layer_name": f"{layer_name}.weight",
                "num_samples": int(activation_matrix.shape[0]),
                "feature_dim": int(activation_matrix.shape[1]),
                "m": m,
                "activation_effective_rank": r_eff,
                "activation_normalized_effective_rank": r_norm,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantify convolution layer redundancy using effective rank (supports CNN .pth and YOLO .pt checkpoints)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/cifar10/best_Resnet101-CIFAR10_model.pth",
        help="Path to model checkpoint (.pth/.pt).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="result/cifar10/redundancy_quantify",
        help="Directory to save CSVs and plots.",
    )
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help="Optional path to initialization checkpoint. If not set, initialization is reconstructed from --init_arch and --init_seed.",
    )
    parser.add_argument(
        "--init_arch",
        type=str,
        default="resnet101",
        help="Architecture used to reconstruct initialization when --init_checkpoint is not provided.",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=10,
        help="Number of classes used by --init_arch when reconstructing initialization.",
    )
    parser.add_argument(
        "--init_seed",
        type=int,
        default=2505,
        help="Torch seed used to reconstruct initialization (default matches train_resnet.py).",
    )
    parser.add_argument(
        "--skip_weight_difference",
        action="store_true",
        help="Skip initialization-vs-trained weight-difference analysis.",
    )
    parser.add_argument(
        "--skip_spectral_profiles",
        action="store_true",
        help="Skip saving one spectral-profile figure per layer.",
    )
    parser.add_argument(
        "--skip_activation_rank",
        action="store_true",
        help="Skip data-dependent activation effective-rank analysis.",
    )
    parser.add_argument(
        "--activation_data",
        type=str,
        default=None,
        help="Activation data source: image directory, txt file of image paths, or YOLO data yaml.",
    )
    parser.add_argument(
        "--activation_split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Split to use when --activation_data is a dataset yaml.",
    )
    parser.add_argument(
        "--activation_max_samples",
        type=int,
        default=32,
        help="Maximum number of samples used to build activation matrices.",
    )
    parser.add_argument(
        "--activation_batch_size",
        type=int,
        default=8,
        help="Batch size used for activation extraction.",
    )
    parser.add_argument(
        "--activation_num_workers",
        type=int,
        default=2,
        help="Number of dataloader workers for CIFAR10 activation extraction.",
    )
    parser.add_argument(
        "--activation_imgsz",
        type=int,
        default=0,
        help="Input image size for activation extraction. Use 0 to infer (32 for ResNet, checkpoint imgsz for YOLO).",
    )
    parser.add_argument(
        "--activation_device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for activation extraction.",
    )
    parser.add_argument(
        "--activation_max_layers",
        type=int,
        default=0,
        help="Maximum number of conv layers for activation rank analysis (0 means all).",
    )
    parser.add_argument(
        "--activation_cifar_data_root",
        type=str,
        default="./data",
        help="CIFAR10 root directory used when activation data is inferred for ResNet checkpoints.",
    )
    parser.add_argument(
        "--rank_over_min_dim_threshold",
        type=float,
        default=None,
        help=(
            "Optional threshold for rank/min-dim. "
            "Prints layers where rank/min-dim < threshold."
        ),
    )
    parser.add_argument(
        "--print_tol",
        action="store_true",
        help=(
            "Print per-layer numerical rank tolerance (tol) and singular-value range "
            "for trained/init conv weights."
        ),
    )
    args = parser.parse_args()
    if args.rank_over_min_dim_threshold is not None and not (0.0 <= args.rank_over_min_dim_threshold <= 1.0):
        raise ValueError("--rank_over_min_dim_threshold must be in the range [0, 1].")

    os.makedirs(args.output_dir, exist_ok=True)

    state_dict, checkpoint_obj = load_state_dict_and_checkpoint_object(args.checkpoint)
    conv_weights = get_conv_weights(state_dict)
    if not conv_weights:
        raise ValueError("No convolution weights found in checkpoint.")
    model_tag = os.path.splitext(os.path.basename(args.checkpoint))[0]
    resnet_like_layout = is_resnet_like_conv_layout(conv_weights)

    shape_rows = compute_conv_shape_rows(conv_weights=conv_weights)
    shape_csv_path = os.path.join(args.output_dir, f"{model_tag}_layer_weight_shapes.csv")
    write_csv(
        shape_csv_path,
        shape_rows,
        fieldnames=[
            "layer_index",
            "layer_name",
            "cout",
            "cin",
            "kh",
            "kw",
            "matrix_rows",
            "matrix_cols",
            "matrix_m",
            "matrix_aspect_ratio_cols_over_rows",
        ],
    )
    shape_plot_path = os.path.join(args.output_dir, f"{model_tag}_layer_weight_dimensions.png")
    plot_weight_dimensions(shape_rows=shape_rows, out_path=shape_plot_path)
    kw_plot_path = os.path.join(args.output_dir, f"{model_tag}_layer_kw_only.png")
    kh_plot_path = os.path.join(args.output_dir, f"{model_tag}_layer_kh_only.png")
    cin_plot_path = os.path.join(args.output_dir, f"{model_tag}_layer_cin_only.png")
    cout_plot_path = os.path.join(args.output_dir, f"{model_tag}_layer_cout_only.png")
    plot_single_weight_dimension(
        shape_rows=shape_rows,
        key="kw",
        y_label="kw",
        title="Kernel Width (kw) per Convolution Layer",
        out_path=kw_plot_path,
    )
    plot_single_weight_dimension(
        shape_rows=shape_rows,
        key="kh",
        y_label="kh",
        title="Kernel Height (kh) per Convolution Layer",
        out_path=kh_plot_path,
    )
    plot_single_weight_dimension(
        shape_rows=shape_rows,
        key="cin",
        y_label="Cin",
        title="Input Channels (Cin) per Convolution Layer",
        out_path=cin_plot_path,
    )
    plot_single_weight_dimension(
        shape_rows=shape_rows,
        key="cout",
        y_label="Cout",
        title="Output Channels (Cout) per Convolution Layer",
        out_path=cout_plot_path,
    )

    param_rows = compute_conv_parameter_rows(conv_weights=conv_weights, state_dict=state_dict)
    param_csv_path = os.path.join(args.output_dir, f"{model_tag}_layer_num_parameters.csv")
    write_csv(
        param_csv_path,
        param_rows,
        fieldnames=["layer_index", "layer_name", "weight_params", "bias_params", "num_parameters"],
    )
    param_plot_path = os.path.join(args.output_dir, f"{model_tag}_layer_num_parameters.png")
    plot_metric(
        [int(row["layer_index"]) for row in param_rows],
        [float(row["num_parameters"]) for row in param_rows],
        y_label="Number of parameters",
        title="Number of Parameters per Convolution Layer",
        out_path=param_plot_path,
    )

    rows_eff: List[Dict[str, object]] = []
    rows_norm: List[Dict[str, object]] = []
    rows_stable: List[Dict[str, object]] = []
    rows_stable_norm: List[Dict[str, object]] = []
    rank_diag_rows: List[Dict[str, object]] = []
    spectral_profile_paths: List[str] = []

    for idx, (name, weight) in enumerate(conv_weights, start=1):
        cout, cin, kh, kw = [int(x) for x in weight.shape]
        matrix_rows = cout
        matrix_cols = cin * kh * kw
        matrix_m = min(matrix_rows, matrix_cols)
        weight_numel = int(weight.numel())
        (
            normalized_singular_values,
            r_eff,
            r_norm,
            m,
            matrix_rank,
            rank_over_m,
            rank_diag,
        ) = compute_spectral_stats_and_diagnostics(weight)
        stable_rank, normalized_stable_rank = compute_stable_rank_from_normalized_singular_values(
            normalized_singular_values,
            m,
        )
        rows_eff.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "cout": cout,
                "cin": cin,
                "kh": kh,
                "kw": kw,
                "weight_numel": weight_numel,
                "matrix_rows": matrix_rows,
                "matrix_cols": matrix_cols,
                "matrix_m": matrix_m,
                "m": m,
                "matrix_rank": matrix_rank,
                "matrix_rank_over_m": rank_over_m,
                "effective_rank": r_eff,
            }
        )
        rows_norm.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "cout": cout,
                "cin": cin,
                "kh": kh,
                "kw": kw,
                "weight_numel": weight_numel,
                "matrix_rows": matrix_rows,
                "matrix_cols": matrix_cols,
                "matrix_m": matrix_m,
                "m": m,
                "matrix_rank": matrix_rank,
                "matrix_rank_over_m": rank_over_m,
                "normalized_effective_rank": r_norm,
            }
        )
        rows_stable.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "cout": cout,
                "cin": cin,
                "kh": kh,
                "kw": kw,
                "weight_numel": weight_numel,
                "matrix_rows": matrix_rows,
                "matrix_cols": matrix_cols,
                "matrix_m": matrix_m,
                "m": m,
                "matrix_rank": matrix_rank,
                "matrix_rank_over_m": rank_over_m,
                "stable_rank": stable_rank,
            }
        )
        rows_stable_norm.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "cout": cout,
                "cin": cin,
                "kh": kh,
                "kw": kw,
                "weight_numel": weight_numel,
                "matrix_rows": matrix_rows,
                "matrix_cols": matrix_cols,
                "matrix_m": matrix_m,
                "m": m,
                "matrix_rank": matrix_rank,
                "matrix_rank_over_m": rank_over_m,
                "normalized_stable_rank": normalized_stable_rank,
            }
        )
        rank_diag_rows.append(build_rank_diagnostics_row(layer_index=idx, layer_name=name, rank_diag=rank_diag))

        if not args.skip_spectral_profiles:
            layer_name_no_weight = name.removesuffix(".weight")
            safe_layer_name = sanitize_for_filename(layer_name_no_weight.replace(".", "_"))
            spectral_profiles_dir = os.path.join(args.output_dir, f"{model_tag}_spectral_profiles")
            os.makedirs(spectral_profiles_dir, exist_ok=True)
            spectral_path = os.path.join(
                spectral_profiles_dir,
                f"{idx:03d}_{safe_layer_name}_spectral_profile.png",
            )
            plot_spectral_profile(
                normalized_singular_values=normalized_singular_values,
                layer_index=idx,
                layer_name=layer_name_no_weight,
                out_path=spectral_path,
            )
            spectral_profile_paths.append(spectral_path)

    eff_csv_path = os.path.join(args.output_dir, f"{model_tag}_effective_rank.csv")
    norm_csv_path = os.path.join(args.output_dir, f"{model_tag}_normalized_effective_rank.csv")
    stable_csv_path = os.path.join(args.output_dir, f"{model_tag}_stable_rank.csv")
    stable_norm_csv_path = os.path.join(args.output_dir, f"{model_tag}_normalized_stable_rank.csv")
    rank_diag_csv_path = os.path.join(args.output_dir, f"{model_tag}_rank_diagnostics.csv")
    write_csv(
        eff_csv_path,
        rows_eff,
        fieldnames=[
            "layer_index",
            "layer_name",
            "cout",
            "cin",
            "kh",
            "kw",
            "weight_numel",
            "matrix_rows",
            "matrix_cols",
            "matrix_m",
            "m",
            "matrix_rank",
            "matrix_rank_over_m",
            "effective_rank",
        ],
    )
    write_csv(
        norm_csv_path,
        rows_norm,
        fieldnames=[
            "layer_index",
            "layer_name",
            "cout",
            "cin",
            "kh",
            "kw",
            "weight_numel",
            "matrix_rows",
            "matrix_cols",
            "matrix_m",
            "m",
            "matrix_rank",
            "matrix_rank_over_m",
            "normalized_effective_rank",
        ],
    )
    write_csv(
        stable_csv_path,
        rows_stable,
        fieldnames=[
            "layer_index",
            "layer_name",
            "cout",
            "cin",
            "kh",
            "kw",
            "weight_numel",
            "matrix_rows",
            "matrix_cols",
            "matrix_m",
            "m",
            "matrix_rank",
            "matrix_rank_over_m",
            "stable_rank",
        ],
    )
    write_csv(
        stable_norm_csv_path,
        rows_stable_norm,
        fieldnames=[
            "layer_index",
            "layer_name",
            "cout",
            "cin",
            "kh",
            "kw",
            "weight_numel",
            "matrix_rows",
            "matrix_cols",
            "matrix_m",
            "m",
            "matrix_rank",
            "matrix_rank_over_m",
            "normalized_stable_rank",
        ],
    )
    write_csv(
        rank_diag_csv_path,
        rank_diag_rows,
        fieldnames=RANK_DIAGNOSTICS_FIELDNAMES,
    )

    layer_indices = [row["layer_index"] for row in rows_eff]
    eff_values = [float(row["effective_rank"]) for row in rows_eff]
    norm_values = [float(row["normalized_effective_rank"]) for row in rows_norm]
    stable_values = [float(row["stable_rank"]) for row in rows_stable]
    stable_norm_values = [float(row["normalized_stable_rank"]) for row in rows_stable_norm]

    eff_plot_path = os.path.join(args.output_dir, f"{model_tag}_effective_rank.png")
    norm_plot_path = os.path.join(args.output_dir, f"{model_tag}_normalized_effective_rank.png")
    stable_plot_path = os.path.join(args.output_dir, f"{model_tag}_stable_rank.png")
    stable_norm_plot_path = os.path.join(args.output_dir, f"{model_tag}_normalized_stable_rank.png")
    plot_metric(
        layer_indices,
        eff_values,
        y_label="Effective rank",
        title="Effective Rank per Convolution Layer",
        out_path=eff_plot_path,
    )
    plot_metric(
        layer_indices,
        norm_values,
        y_label="Normalized effective rank",
        title="Normalized Effective Rank per Convolution Layer",
        out_path=norm_plot_path,
    )
    plot_metric(
        layer_indices,
        stable_values,
        y_label="Stable rank",
        title="Stable Rank per Convolution Layer",
        out_path=stable_plot_path,
    )
    plot_metric(
        layer_indices,
        stable_norm_values,
        y_label="Normalized stable rank",
        title="Normalized Stable Rank per Convolution Layer",
        out_path=stable_norm_plot_path,
    )

    # Requested figure set (Fig 1..12)
    fig1_path = os.path.join(args.output_dir, f"{model_tag}_fig1_cout.png")
    fig2_path = os.path.join(args.output_dir, f"{model_tag}_fig2_cin.png")
    fig3_path = os.path.join(args.output_dir, f"{model_tag}_fig3_kh.png")
    fig4_path = os.path.join(args.output_dir, f"{model_tag}_fig4_kw.png")
    fig5_path = os.path.join(args.output_dir, f"{model_tag}_fig5_cout_cin_kh_kw_product.png")
    fig6_path = os.path.join(args.output_dir, f"{model_tag}_fig6_matrix_rank.png")
    fig7_path = os.path.join(args.output_dir, f"{model_tag}_fig7_effective_rank.png")
    fig8_path = os.path.join(args.output_dir, f"{model_tag}_fig8_rank_over_min_dim.png")
    fig11_path = os.path.join(args.output_dir, f"{model_tag}_fig11_normalized_stable_rank.png")
    fig12_path = os.path.join(args.output_dir, f"{model_tag}_fig12_normalized_effective_rank.png")
    fig10_path = os.path.join(args.output_dir, f"{model_tag}_fig10_num_weights_log_scale.png")
    fig8_init_path: Optional[str] = None
    fig8_init_csv_path: Optional[str] = None
    fig9_path: Optional[str] = None
    fig12_layer_indices, fig12_values, fig12_x_ticks, fig12_title = build_fig12_series(
        model_tag,
        state_dict,
        rows_norm,
    )

    plot_metric(
        layer_indices,
        [float(row["cout"]) for row in rows_eff],
        y_label="Cout",
        title="Fig 1: Cout per Layer",
        out_path=fig1_path,
    )
    plot_metric(
        layer_indices,
        [float(row["cin"]) for row in rows_eff],
        y_label="Cin",
        title="Fig 2: Cin per Layer",
        out_path=fig2_path,
    )
    plot_metric(
        layer_indices,
        [float(row["kh"]) for row in rows_eff],
        y_label="kh",
        title="Fig 3: kh per Layer",
        out_path=fig3_path,
    )
    plot_metric(
        layer_indices,
        [float(row["kw"]) for row in rows_eff],
        y_label="kw",
        title="Fig 4: kw per Layer",
        out_path=fig4_path,
    )
    plot_metric(
        layer_indices,
        [float(row["weight_numel"]) for row in rows_eff],
        y_label="Cout*Cin*kh*kw",
        title="Fig 5: Weight Tensor Size per Layer",
        out_path=fig5_path,
    )
    plot_metric(
        layer_indices,
        [float(row["matrix_rank"]) for row in rows_eff],
        y_label="Rank",
        title="Fig 6: Rank of (Cout x Cin*kh*kw) Matrix",
        out_path=fig6_path,
    )
    plot_metric(
        layer_indices,
        [float(row["effective_rank"]) for row in rows_eff],
        y_label="Effective rank",
        title="Fig 7: Effective Rank of (Cout x Cin*kh*kw) Matrix",
        out_path=fig7_path,
    )
    plot_metric(
        fig12_layer_indices,
        fig12_values,
        y_label=r"$\bar{r}_{\mathrm{eff}}(W^{(\ell)})$",
        title=fig12_title,
        out_path=fig12_path,
        x_label=r"Layer index $\ell$",
        figsize=(4, 2.5),
        dpi=1000,
        tight_layout_pad=0.2,
        bbox_inches="tight",
        pad_inches=0.02,
        x_ticks=fig12_x_ticks,
        x_padding=1.5,
    )
    plot_metric(
        layer_indices,
        [float(row["matrix_rank_over_m"]) for row in rows_eff],
        y_label="rank / min(Cout, Cin*kh*kw)",
        title="Fig 8: Normalized Matrix Rank per Layer",
        out_path=fig8_path,
    )
    plot_metric(
        layer_indices,
        stable_norm_values,
        y_label="stable rank / min(Cout, Cin*kh*kw)",
        title="Fig 11: Normalized Stable Rank per Layer",
        out_path=fig11_path,
    )
    plot_metric(
        layer_indices,
        [float(row["weight_numel"]) for row in rows_eff],
        y_label="#weights (log scale)",
        title="Fig 10: Number of Weights per Layer (Log Scale)",
        out_path=fig10_path,
        y_scale="log",
    )

    low_rank_layers: List[Dict[str, object]] = []
    if args.rank_over_min_dim_threshold is not None:
        low_rank_layers = find_layers_below_rank_over_min_dim_threshold(
            rows=rows_eff,
            threshold=args.rank_over_min_dim_threshold,
        )

    diff_csv_path: Optional[str] = None
    diff_plot_path: Optional[str] = None
    norm_dist_csv_path: Optional[str] = None
    norm_dist_plot_path: Optional[str] = None
    diff_rows: List[Dict[str, object]] = []
    init_rank_rows: List[Dict[str, object]] = []
    init_rank_diag_rows: List[Dict[str, object]] = []
    init_rank_diag_csv_path: Optional[str] = None
    init_source = "skipped"
    auto_skipped_weight_difference = False
    auto_skip_reason = ""

    if (not args.skip_weight_difference) and (not auto_skipped_weight_difference):
        if args.init_checkpoint is not None:
            init_state_dict = load_state_dict_from_checkpoint(args.init_checkpoint)
            init_source = args.init_checkpoint
        elif resnet_like_layout:
            torch.manual_seed(args.init_seed)
            init_model = build_resnet_model(args.init_arch.lower(), args.num_classes)
            init_state_dict = OrderedDict(init_model.state_dict())
            init_source = (
                f"reconstructed ({args.init_arch}, seed={args.init_seed}, num_classes={args.num_classes})"
            )
        elif args.checkpoint.lower().endswith(".pt"):
            try:
                init_state_dict, init_source = build_yolo_init_state_dict(
                    checkpoint_path=args.checkpoint,
                    checkpoint_obj=checkpoint_obj,
                    fallback_seed=args.init_seed,
                )
            except Exception as exc:  # noqa: BLE001
                auto_skipped_weight_difference = True
                auto_skip_reason = str(exc)
                print(
                    "Weight-difference analysis auto-skipped: failed to reconstruct YOLO init state. "
                    "Pass --init_checkpoint to force a specific init reference."
                )
        else:
            auto_skipped_weight_difference = True
            auto_skip_reason = (
                "non-ResNet checkpoint without --init_checkpoint and unsupported auto-init reconstruction."
            )
            print(
                "Weight-difference analysis auto-skipped: non-ResNet checkpoint without --init_checkpoint. "
                "Pass --init_checkpoint to enable trained-vs-init comparison."
            )

        if not auto_skipped_weight_difference:
            init_conv_weight_dict = get_conv_weight_dict(init_state_dict)
            init_rank_diag_rows = compute_rank_diagnostics_rows_for_reference(
                trained_conv_weights=conv_weights,
                reference_conv_weight_dict=init_conv_weight_dict,
            )
            init_rank_rows = [
                {
                    "layer_index": int(row["layer_index"]),
                    "layer_name": row["layer_name"],
                    "matrix_rank": int(row["matrix_rank"]),
                    "matrix_rank_over_m": float(row["matrix_rank_over_m"]),
                }
                for row in init_rank_diag_rows
            ]
            fig8_init_csv_path = os.path.join(args.output_dir, f"{model_tag}_init_rank_over_min_dim.csv")
            write_csv(
                fig8_init_csv_path,
                init_rank_rows,
                fieldnames=["layer_index", "layer_name", "matrix_rank", "matrix_rank_over_m"],
            )
            init_rank_diag_csv_path = os.path.join(args.output_dir, f"{model_tag}_init_rank_diagnostics.csv")
            write_csv(
                init_rank_diag_csv_path,
                init_rank_diag_rows,
                fieldnames=RANK_DIAGNOSTICS_FIELDNAMES,
            )
            fig8_init_path = os.path.join(args.output_dir, f"{model_tag}_fig8_rank_over_min_dim_init.png")
            plot_metric(
                [int(row["layer_index"]) for row in init_rank_rows],
                [float(row["matrix_rank_over_m"]) for row in init_rank_rows],
                y_label="rank / min(Cout, Cin*kh*kw)",
                title="Fig 8 (Initialization): Normalized Matrix Rank per Layer",
                out_path=fig8_init_path,
            )
            diff_rows = compute_weight_differences(conv_weights, init_conv_weight_dict)
            diff_csv_path = os.path.join(args.output_dir, f"{model_tag}_weight_difference.csv")
            write_csv(
                diff_csv_path,
                diff_rows,
                fieldnames=[
                    "layer_index",
                    "layer_name",
                    "weight_size",
                    "weight_diff_fro",
                    "weight_diff_fro_relative_to_init",
                    "normalized_distance",
                ],
            )
            norm_dist_csv_path = os.path.join(args.output_dir, f"{model_tag}_normalized_distance.csv")
            write_csv(
                norm_dist_csv_path,
                diff_rows,
                fieldnames=["layer_index", "layer_name", "weight_size", "normalized_distance"],
            )
            diff_plot_path = os.path.join(args.output_dir, f"{model_tag}_weight_difference.png")
            plot_metric(
                [int(row["layer_index"]) for row in diff_rows],
                [float(row["weight_diff_fro"]) for row in diff_rows],
                y_label="Weight difference (Frobenius norm)",
                title="Per-Layer Weight Difference: Trained vs Initialization",
                out_path=diff_plot_path,
            )
            norm_dist_plot_path = os.path.join(args.output_dir, f"{model_tag}_normalized_distance.png")
            plot_metric(
                [int(row["layer_index"]) for row in diff_rows],
                [float(row["normalized_distance"]) for row in diff_rows],
                y_label="Normalized distance (difference_l / size_l)",
                title="Per-Layer Normalized Distance",
                out_path=norm_dist_plot_path,
            )
            fig9_path = os.path.join(args.output_dir, f"{model_tag}_fig9_norm_diff_over_num_weights.png")
            plot_metric(
                [int(row["layer_index"]) for row in diff_rows],
                [float(row["normalized_distance"]) for row in diff_rows],
                y_label="||W_init - W_final|| / #weights",
                title="Fig 9: Weight Distance Normalized by Number of Weights",
                out_path=fig9_path,
            )

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Detected convolution layers: {len(conv_weights)}")
    print(f"Layer-shape CSV: {shape_csv_path}")
    print(f"Layer-dimensions plot: {shape_plot_path}")
    print(f"kw-only plot: {kw_plot_path}")
    print(f"kh-only plot: {kh_plot_path}")
    print(f"Cin-only plot: {cin_plot_path}")
    print(f"Cout-only plot: {cout_plot_path}")
    print(f"Layer-parameter CSV: {param_csv_path}")
    print(f"Layer-parameter plot: {param_plot_path}")
    print(f"Effective-rank CSV: {eff_csv_path}")
    print(f"Normalized effective-rank CSV: {norm_csv_path}")
    print(f"Stable-rank CSV: {stable_csv_path}")
    print(f"Normalized stable-rank CSV: {stable_norm_csv_path}")
    print(f"Rank diagnostics CSV: {rank_diag_csv_path}")
    print(f"Effective-rank plot: {eff_plot_path}")
    print(f"Normalized effective-rank plot: {norm_plot_path}")
    print(f"Stable-rank plot: {stable_plot_path}")
    print(f"Normalized stable-rank plot: {stable_norm_plot_path}")
    print(f"Fig 1 (Cout): {fig1_path}")
    print(f"Fig 2 (Cin): {fig2_path}")
    print(f"Fig 3 (kh): {fig3_path}")
    print(f"Fig 4 (kw): {fig4_path}")
    print(f"Fig 5 (Cout*Cin*kh*kw): {fig5_path}")
    print(f"Fig 6 (matrix rank): {fig6_path}")
    print(f"Fig 7 (effective rank): {fig7_path}")
    print(f"Fig 8 (rank/min-dim): {fig8_path}")
    print(f"Fig 11 (normalized stable rank): {fig11_path}")
    print(f"Fig 12 (normalized effective rank): {fig12_path}")
    if fig8_init_path is not None:
        print(f"Fig 8 (init rank/min-dim): {fig8_init_path}")
        print(f"Fig 8 (init rank/min-dim) CSV: {fig8_init_csv_path}")
        print(f"Init rank diagnostics CSV: {init_rank_diag_csv_path}")
    else:
        print("Fig 8 (init rank/min-dim): skipped")
        print("Init rank diagnostics CSV: skipped")
    print(f"Fig 10 (#weights, log scale): {fig10_path}")
    print_rank_diagnostics_summary(rank_diag_rows, "Trained weights")
    if init_rank_diag_rows:
        print_rank_diagnostics_summary(init_rank_diag_rows, "Initialization weights")
    if args.print_tol:
        print_layer_tolerances(rank_diag_rows, "Trained weights")
        if init_rank_diag_rows:
            print_layer_tolerances(init_rank_diag_rows, "Initialization weights")
    if args.rank_over_min_dim_threshold is not None:
        threshold = args.rank_over_min_dim_threshold
        print(f"Rank/min-dim threshold: {threshold}")
        if low_rank_layers:
            print(f"Layers with rank/min-dim < {threshold}: {len(low_rank_layers)}")
            for row in low_rank_layers:
                print(
                    f"  - layer_index={int(row['layer_index'])}, "
                    f"layer_name={row['layer_name']}, "
                    f"rank_over_min_dim={float(row['matrix_rank_over_m']):.6f}"
                )
        else:
            print(f"No layers with rank/min-dim < {threshold}")
    if args.skip_spectral_profiles:
        print("Spectral-profile figures: skipped")
    else:
        spectral_profiles_dir = os.path.join(args.output_dir, f"{model_tag}_spectral_profiles")
        print(f"Spectral-profile figures: {len(spectral_profile_paths)}")
        print(f"Spectral-profile directory: {spectral_profiles_dir}")
    if args.skip_weight_difference:
        print("Weight-difference analysis: skipped")
    elif auto_skipped_weight_difference:
        print("Weight-difference analysis: auto-skipped (provide --init_checkpoint to enable)")
        if auto_skip_reason:
            print(f"Auto-skip reason: {auto_skip_reason}")
        print("Fig 9: skipped")
    else:
        print(f"Initialization source: {init_source}")
        print(f"Weight-difference CSV: {diff_csv_path}")
        print(f"Weight-difference plot: {diff_plot_path}")
        print(f"Normalized-distance CSV: {norm_dist_csv_path}")
        print(f"Normalized-distance plot: {norm_dist_plot_path}")
        print(f"Fig 9 (||init-final||/#weights): {fig9_path}")

    activation_eff_csv_path: Optional[str] = None
    activation_norm_csv_path: Optional[str] = None
    activation_eff_plot_path: Optional[str] = None
    activation_norm_plot_path: Optional[str] = None
    activation_rows: List[Dict[str, object]] = []
    activation_skipped_reason = ""

    if args.skip_activation_rank:
        activation_skipped_reason = "disabled by --skip_activation_rank"
    elif args.activation_max_samples <= 0:
        activation_skipped_reason = "activation_max_samples <= 0"
    else:
        try:
            activation_imgsz = infer_activation_imgsz(
                requested_imgsz=args.activation_imgsz,
                resnet_like_layout=resnet_like_layout,
                checkpoint_obj=checkpoint_obj,
            )
            activation_batches = build_activation_input_batches(
                checkpoint_path=args.checkpoint,
                checkpoint_obj=checkpoint_obj,
                resnet_like_layout=resnet_like_layout,
                activation_data=args.activation_data,
                activation_split=args.activation_split,
                max_samples=args.activation_max_samples,
                batch_size=args.activation_batch_size,
                num_workers=args.activation_num_workers,
                imgsz=activation_imgsz,
                cifar_data_root=args.activation_cifar_data_root,
            )
            if not activation_batches:
                raise RuntimeError("No activation batches were constructed.")

            activation_model = build_model_for_activation_analysis(
                checkpoint_path=args.checkpoint,
                state_dict=state_dict,
                resnet_like_layout=resnet_like_layout,
                resnet_arch=args.init_arch.lower(),
                num_classes=args.num_classes,
            )
            activation_device = torch.device(args.activation_device)
            if activation_device.type == "cuda" and not torch.cuda.is_available():
                activation_device = torch.device("cpu")
            activation_model = activation_model.to(activation_device)
            activation_model.eval()

            conv_layer_names = [name.removesuffix(".weight") for name, _ in conv_weights]
            if args.activation_max_layers > 0:
                conv_layer_names = conv_layer_names[: args.activation_max_layers]

            activation_rows = compute_data_dependent_activation_ranks(
                model=activation_model,
                conv_layer_names=conv_layer_names,
                activation_batches=activation_batches,
                max_samples=args.activation_max_samples,
                device=activation_device,
            )
            if not activation_rows:
                raise RuntimeError("No activation ranks were computed.")

            activation_eff_csv_path = os.path.join(
                args.output_dir,
                f"{model_tag}_activation_effective_rank.csv",
            )
            activation_norm_csv_path = os.path.join(
                args.output_dir,
                f"{model_tag}_activation_normalized_effective_rank.csv",
            )
            write_csv(
                activation_eff_csv_path,
                activation_rows,
                fieldnames=[
                    "layer_index",
                    "layer_name",
                    "num_samples",
                    "feature_dim",
                    "m",
                    "activation_effective_rank",
                ],
            )
            write_csv(
                activation_norm_csv_path,
                activation_rows,
                fieldnames=[
                    "layer_index",
                    "layer_name",
                    "num_samples",
                    "feature_dim",
                    "m",
                    "activation_normalized_effective_rank",
                ],
            )
            activation_eff_plot_path = os.path.join(
                args.output_dir,
                f"{model_tag}_activation_effective_rank.png",
            )
            activation_norm_plot_path = os.path.join(
                args.output_dir,
                f"{model_tag}_activation_normalized_effective_rank.png",
            )
            plot_metric(
                [int(row["layer_index"]) for row in activation_rows],
                [float(row["activation_effective_rank"]) for row in activation_rows],
                y_label="Activation effective rank",
                title="Data-dependent Effective Rank per Convolution Layer",
                out_path=activation_eff_plot_path,
            )
            plot_metric(
                [int(row["layer_index"]) for row in activation_rows],
                [float(row["activation_normalized_effective_rank"]) for row in activation_rows],
                y_label="Activation normalized effective rank",
                title="Data-dependent Normalized Effective Rank per Convolution Layer",
                out_path=activation_norm_plot_path,
            )
        except Exception as exc:  # noqa: BLE001
            activation_skipped_reason = str(exc)

    if activation_rows:
        print(f"Activation layers processed: {len(activation_rows)}")
        print(f"Activation effective-rank CSV: {activation_eff_csv_path}")
        print(f"Activation normalized effective-rank CSV: {activation_norm_csv_path}")
        print(f"Activation effective-rank plot: {activation_eff_plot_path}")
        print(f"Activation normalized effective-rank plot: {activation_norm_plot_path}")
    else:
        print(f"Activation rank analysis: skipped ({activation_skipped_reason})")


if __name__ == "__main__":
    main()
