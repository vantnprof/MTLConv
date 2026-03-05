import argparse
import csv
import math
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import torch

from src.resnet.resnet import resnet18, resnet34, resnet50, resnet101, resnet152


def extract_state_dict(ckpt_obj: object) -> OrderedDict:
    if isinstance(ckpt_obj, OrderedDict):
        return ckpt_obj
    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "model_state_dict", "net"):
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


def compute_spectral_stats(weight: torch.Tensor) -> Tuple[torch.Tensor, float, float, int]:
    # Unfold conv kernel: (Cout, Cin, kh, kw) -> (Cout, Cin*kh*kw)
    matrix = weight.detach().to(dtype=torch.float32, device="cpu").reshape(weight.shape[0], -1)
    m = min(matrix.shape[0], matrix.shape[1])
    if m == 0:
        return torch.zeros(0), 0.0, 0.0, 0

    singular_values = torch.linalg.svdvals(matrix)
    singular_sum = float(singular_values.sum().item())
    if singular_sum <= 0.0:
        return torch.zeros_like(singular_values), 0.0, 0.0, m

    p = singular_values / singular_sum
    p = p[p > 0]
    entropy = float(-(p * torch.log(p)).sum().item())
    r_eff = math.exp(entropy)
    r_norm = r_eff / m
    return singular_values / singular_sum, r_eff, r_norm, m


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
) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(layer_indices, values, marker="o", linewidth=1.5, markersize=3)
    plt.xlabel("Layer index")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def sanitize_for_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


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
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    state_dict, checkpoint_obj = load_state_dict_and_checkpoint_object(args.checkpoint)
    conv_weights = get_conv_weights(state_dict)
    if not conv_weights:
        raise ValueError("No convolution weights found in checkpoint.")
    model_tag = os.path.splitext(os.path.basename(args.checkpoint))[0]
    resnet_like_layout = is_resnet_like_conv_layout(conv_weights)

    rows_eff: List[Dict[str, object]] = []
    rows_norm: List[Dict[str, object]] = []
    spectral_profile_paths: List[str] = []

    for idx, (name, weight) in enumerate(conv_weights, start=1):
        normalized_singular_values, r_eff, r_norm, m = compute_spectral_stats(weight)
        rows_eff.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "m": m,
                "effective_rank": r_eff,
            }
        )
        rows_norm.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "m": m,
                "normalized_effective_rank": r_norm,
            }
        )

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
    write_csv(
        eff_csv_path,
        rows_eff,
        fieldnames=["layer_index", "layer_name", "m", "effective_rank"],
    )
    write_csv(
        norm_csv_path,
        rows_norm,
        fieldnames=["layer_index", "layer_name", "m", "normalized_effective_rank"],
    )

    layer_indices = [row["layer_index"] for row in rows_eff]
    eff_values = [float(row["effective_rank"]) for row in rows_eff]
    norm_values = [float(row["normalized_effective_rank"]) for row in rows_norm]

    eff_plot_path = os.path.join(args.output_dir, f"{model_tag}_effective_rank.png")
    norm_plot_path = os.path.join(args.output_dir, f"{model_tag}_normalized_effective_rank.png")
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

    diff_csv_path: Optional[str] = None
    diff_plot_path: Optional[str] = None
    norm_dist_csv_path: Optional[str] = None
    norm_dist_plot_path: Optional[str] = None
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

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Detected convolution layers: {len(conv_weights)}")
    print(f"Effective-rank CSV: {eff_csv_path}")
    print(f"Normalized effective-rank CSV: {norm_csv_path}")
    print(f"Effective-rank plot: {eff_plot_path}")
    print(f"Normalized effective-rank plot: {norm_plot_path}")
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
    else:
        print(f"Initialization source: {init_source}")
        print(f"Weight-difference CSV: {diff_csv_path}")
        print(f"Weight-difference plot: {diff_plot_path}")
        print(f"Normalized-distance CSV: {norm_dist_csv_path}")
        print(f"Normalized-distance plot: {norm_dist_plot_path}")


if __name__ == "__main__":
    main()
