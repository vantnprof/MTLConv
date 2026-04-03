import argparse
import copy
from contextlib import contextmanager
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import wandb

from evaluation_dotav1 import ensure_ultralytics_patch_shims, register_custom_ultralytics_modules
from src.lowrank.lowrank_bottleneck import LowRankConv2dConv
from src.mlconv.mlconv_bottleneck import MLconvConv
from src.mtl.mtl_bottleneck import MTLConv
from utils.replacement_selection import (
    compute_normalized_effective_rank,
    load_state_dict_from_checkpoint,
    select_checkpoint_conv_layers_by_metric,
)


ensure_ultralytics_patch_shims()
from ultralytics import YOLO


YOLO_METHOD_CHOICES = ("auto", "vanilla", "lowrank", "mlconv", "mtl", "dmtl", "rkmtl")


def resolve_method_from_model_config(model_config: str) -> str:
    config_name = os.path.basename(model_config).lower()
    if "rkmtl" in config_name:
        return "rkmtl"
    if "dmtl" in config_name:
        return "dmtl"
    if ("mtl" in config_name and "lowrank" in config_name) or ("lr-mtl" in config_name):
        raise ValueError(
            f"Unsupported model config '{model_config}': hybrid low-rank + MTL is removed. "
            "Use one of: vanilla, lowrank, mlconv, D-MTL, or Rk-MTL."
        )
    if "mlconv" in config_name and "mtl" in config_name:
        raise ValueError(
            f"Unsupported model config '{model_config}': hybrid mlconv+mtl is not supported."
        )
    if "mtl" in config_name:
        return "mtl"
    if "mlconv" in config_name:
        return "mlconv"
    if "lowrank" in config_name:
        return "lowrank"
    return "vanilla"


def resolve_method(model_config: str, explicit_method: str) -> str:
    if explicit_method != "auto":
        return explicit_method
    return resolve_method_from_model_config(model_config)


def resolve_variant_model_config(model_config: str, method: str) -> str:
    if method not in {"lowrank", "mlconv"}:
        return model_config

    config_path = Path(model_config)
    config_name_lower = config_path.name.lower()
    if method in config_name_lower:
        return model_config
    if config_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(
            f"--method {method} requires a {method} YAML config or a vanilla YAML that can be mapped to one. "
            f"Got non-YAML --model_config '{model_config}'."
        )

    suffix = "_lowrank.yaml" if method == "lowrank" else "_mlconv.yaml"
    variant_path = config_path.with_name(f"{config_path.stem}{suffix}")
    if variant_path.exists():
        return str(variant_path)
    return model_config


def is_replaceable_yolo_conv_module(
    module: nn.Module,
    skip_1x1_replacement: bool = False,
) -> bool:
    if module.__class__.__name__ != "Conv":
        return False
    conv = getattr(module, "conv", None)
    if not isinstance(conv, nn.Conv2d):
        return False
    if conv.groups != 1:
        return False
    if tuple(int(x) for x in conv.dilation) != (1, 1):
        return False
    if skip_1x1_replacement and tuple(int(x) for x in conv.kernel_size) == (1, 1):
        return False
    return True


def list_replaceable_yolo_conv_names(
    model: nn.Module,
    skip_1x1_replacement: bool = False,
) -> List[str]:
    return [
        module_name
        for module_name, module in model.named_modules()
        if is_replaceable_yolo_conv_module(module, skip_1x1_replacement=skip_1x1_replacement)
    ]


def select_last_yolo_conv_names(
    model: nn.Module,
    count: int,
    skip_1x1_replacement: bool = True,
) -> Tuple[List[str], int]:
    if count < 0:
        raise ValueError("--T must be non-negative.")
    eligible = list_replaceable_yolo_conv_names(
        model,
        skip_1x1_replacement=skip_1x1_replacement,
    )
    if count == 0:
        return [], len(eligible)
    return eligible[-count:], len(eligible)


def select_yolo_conv_names_by_normalized_effective_rank(
    model: nn.Module,
    checkpoint_path: str,
    threshold: float,
    skip_1x1_replacement: bool = True,
) -> Tuple[List[str], List[Tuple[str, float]], int, int]:
    eligible = list_replaceable_yolo_conv_names(
        model,
        skip_1x1_replacement=skip_1x1_replacement,
    )
    return select_checkpoint_conv_layers_by_metric(
        checkpoint_path=checkpoint_path,
        eligible_module_names=eligible,
        threshold=threshold,
        metric_fn=compute_normalized_effective_rank,
        skip_1x1=skip_1x1_replacement,
        weight_key_suffix=".conv.weight",
    )


def _compress_pair(value: Tuple[int, int]) -> int | Tuple[int, int]:
    if len(value) == 2 and value[0] == value[1]:
        return int(value[0])
    return tuple(int(v) for v in value)


def build_yolo_replacement_module(
    source_module: nn.Module,
    method: str,
    rank: Optional[int],
) -> nn.Module:
    conv = getattr(source_module, "conv")
    kernel_size = _compress_pair(tuple(int(v) for v in conv.kernel_size))
    stride = _compress_pair(tuple(int(v) for v in conv.stride))
    padding = _compress_pair(tuple(int(v) for v in conv.padding))
    dilation = _compress_pair(tuple(int(v) for v in conv.dilation))
    act = copy.deepcopy(getattr(source_module, "act", nn.Identity()))

    if method in {"dmtl", "rkmtl"}:
        replacement = MTLConv(
            conv.in_channels,
            conv.out_channels,
            k=kernel_size,
            s=stride,
            p=padding,
            g=conv.groups,
            d=dilation,
            act=act,
        )
    elif method == "lowrank":
        if rank is None:
            raise ValueError("--rank is required for lowrank YOLO training.")
        replacement = LowRankConv2dConv(
            conv.in_channels,
            conv.out_channels,
            k=kernel_size,
            s=stride,
            p=padding,
            g=conv.groups,
            d=dilation,
            act=act,
        )
    elif method == "mlconv":
        if rank is None:
            raise ValueError("--rank is required for mlconv YOLO training.")
        replacement = MLconvConv(
            conv.in_channels,
            conv.out_channels,
            k=kernel_size,
            s=stride,
            p=padding,
            g=conv.groups,
            d=dilation,
            act=act,
        )
    else:
        raise ValueError(f"Unsupported replacement method '{method}'.")

    for attr_name in ("i", "f", "type", "np"):
        if hasattr(source_module, attr_name):
            setattr(replacement, attr_name, getattr(source_module, attr_name))
    return replacement


def replace_yolo_conv_modules(
    module: nn.Module,
    method: str,
    rank: Optional[int],
    selected_names: Optional[Sequence[str]],
    parent: str = "",
) -> List[str]:
    replaced: List[str] = []
    selected = set(selected_names) if selected_names is not None else None

    for name, child in module.named_children():
        full_name = f"{parent}.{name}" if parent else name
        if is_replaceable_yolo_conv_module(child, skip_1x1_replacement=False) and (
            selected is None or full_name in selected
        ):
            setattr(module, name, build_yolo_replacement_module(child, method=method, rank=rank))
            replaced.append(full_name)
            continue
        replaced.extend(
            replace_yolo_conv_modules(
                child,
                method=method,
                rank=rank,
                selected_names=selected_names,
                parent=full_name,
            )
        )
    return replaced


def load_weights_into_model(model: YOLO, weights_path: str) -> None:
    state_dict = load_state_dict_from_checkpoint(weights_path)
    incompatible = model.model.load_state_dict(state_dict, strict=False)
    missing = len(getattr(incompatible, "missing_keys", []))
    unexpected = len(getattr(incompatible, "unexpected_keys", []))
    print(
        f"Loaded initialization weights from '{weights_path}' "
        f"(missing_keys={missing}, unexpected_keys={unexpected})."
    )


@contextmanager
def temporary_rank_argv(rank: int | None, enabled: bool) -> None:
    if (not enabled) or rank is None:
        yield
        return
    original_argv = list(sys.argv)
    sys.argv = original_argv + ["--rank", str(int(rank))]
    try:
        yield
    finally:
        sys.argv = original_argv


def validate_args(args: argparse.Namespace, method: str) -> None:
    if args.T is not None and method != "dmtl":
        raise ValueError("--T is only supported for --method dmtl.")
    if args.tau is not None and method != "rkmtl":
        raise ValueError("--tau is only supported for --method rkmtl.")
    if args.selection_checkpoint is not None and method != "rkmtl":
        raise ValueError("--selection_checkpoint is only supported for --method rkmtl.")
    if method == "dmtl" and args.T is None:
        raise ValueError("Provide --T when using D-MTL.")
    if method == "rkmtl":
        if args.tau is None:
            raise ValueError("Provide --tau when using Rk-MTL.")
        if args.selection_checkpoint is None:
            raise ValueError("Provide --selection_checkpoint when using Rk-MTL.")
    if method in {"lowrank", "mlconv"} and args.rank is None:
        raise ValueError(f"Provide --rank when using --method {method}.")
    if method == "mtl" and "mtl" not in os.path.basename(args.model_config).lower():
        raise ValueError(
            "Legacy --method mtl expects an existing MTL YAML config as --model_config. "
            "Use --method dmtl or --method rkmtl for the new automatic MTL strategies."
        )
    if method == "vanilla" and any(value is not None for value in (args.T, args.tau, args.selection_checkpoint)):
        raise ValueError("Vanilla YOLO training does not use --T, --tau, or --selection_checkpoint.")


def build_training_model(args: argparse.Namespace, method: str) -> Tuple[YOLO, List[str]]:
    if method in {"dmtl", "rkmtl"}:
        legacy_method = resolve_method_from_model_config(args.model_config)
        if legacy_method in {"lowrank", "mlconv", "mtl"}:
            raise ValueError(
                f"{method.upper()} requires a vanilla YOLO config/checkpoint as --model_config, "
                f"but got '{args.model_config}'."
            )
        model = YOLO(args.model_config, task="detect")
        if args.weights:
            load_weights_into_model(model, args.weights)

        if method == "dmtl":
            selected_names, eligible_count = select_last_yolo_conv_names(
                model.model,
                count=int(args.T),
                skip_1x1_replacement=True,
            )
            print(
                f"D-MTL auto-select: replacing the last {len(selected_names)} eligible non-1x1 conv layer(s) "
                f"out of {eligible_count} total eligible layer(s)."
            )
        else:
            selected_names, selected_rows, below_count, not_replaceable_count = (
                select_yolo_conv_names_by_normalized_effective_rank(
                    model.model,
                    checkpoint_path=args.selection_checkpoint,
                    threshold=float(args.tau),
                    skip_1x1_replacement=True,
                )
            )
            print(
                f"Rk-MTL auto-select from checkpoint '{args.selection_checkpoint}': "
                f"{below_count} eligible conv layer(s) below tau={args.tau}."
            )
            if not_replaceable_count > 0:
                print(
                    f"Skipped {not_replaceable_count} layer(s) below tau because they are not replaceable."
                )
            for layer_name, value in selected_rows:
                print(f"  - {layer_name} (normalized_effective_rank={value:.6f})")

        replaced_names = replace_yolo_conv_modules(
            model.model,
            method=method,
            rank=None,
            selected_names=selected_names,
        )
        return model, replaced_names

    model_config = resolve_variant_model_config(args.model_config, method)
    with temporary_rank_argv(args.rank, enabled=method in ("lowrank", "mlconv")):
        model = YOLO(model_config, task="detect")
    if args.weights:
        load_weights_into_model(model, args.weights)
    return model, []


def main(args: argparse.Namespace) -> None:
    register_custom_ultralytics_modules()
    method = resolve_method(args.model_config, args.method)
    args.method = method
    validate_args(args, method)

    print(f"Training on: {args.data}")
    print(f"Epochs: {args.epochs}, IoU: {args.iou}, Conf: {args.conf}, NMS: {args.nms}")
    print(f"Using augmentation: {args.aug}")
    print(f"Resolved method: {method}")

    wandb.init(
        project=args.project,
        name=args.exp_name,
        config=vars(args),
    )

    model, replaced_names = build_training_model(args, method)
    if replaced_names:
        print(f"Replaced {len(replaced_names)} YOLO conv layer(s):")
        for layer_name in replaced_names:
            print(f"  - {layer_name}")

    _ = model.train(
        resume=False,
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        save_dir=os.path.join(args.save_dir, args.project, args.exp_name),
        project=args.project,
        name=args.exp_name,
        device=args.device,
        iou=args.iou,
        conf=args.conf,
        nms=args.nms,
        augment=args.aug,
        multi_scale=args.multi_scale,
        amp=False,
        lr0=args.lr,
        close_mosaic=0,
    )

    if args.export:
        model.export(format="onnx")

    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv11 model with Ultralytics")
    parser.add_argument("--model_config", type=str, default="yolo11x.pt", help="YOLO model config YAML file")
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=YOLO_METHOD_CHOICES,
        help=(
            "Training method. Use auto to infer from --model_config. "
            "Preferred values are: vanilla, lowrank, mlconv, dmtl, rkmtl."
        ),
    )
    parser.add_argument("--data", type=str, default=None, help="Dataset YAML file")
    parser.add_argument("--weights", type=str, default=None, help="Path to pretrained weights")
    parser.add_argument("--selection_checkpoint", type=str, default=None, help="Vanilla checkpoint used for Rk-MTL scoring")
    parser.add_argument("--T", type=int, default=None, help="For D-MTL: replace the last T eligible non-1x1 conv layers")
    parser.add_argument("--tau", type=float, default=None, help="For Rk-MTL: normalized effective-rank threshold")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--rank", type=int, default=None, help="Rank for lowrank/mlconv variants.")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--export", action="store_true", help="Whether to export the model to ONNX")
    parser.add_argument("--project", default="Asilomar2026", help="Project name to log to Wandb")
    parser.add_argument("--exp_name", default="YOLOv11_fold0", help="The name of run, include fold index as needed")
    parser.add_argument("--save_dir", default="output/", help="The root of output directory")
    parser.add_argument("--device", type=str, default=torch.device("cuda") if torch.cuda.is_available() else "cpu", help="Device to use for training")
    parser.add_argument("--iou", type=float, default=0.2, help="IoU threshold")
    parser.add_argument("--conf", type=float, default=0.7, help="Confidence threshold")
    parser.add_argument("--nms", action="store_true", help="Enable NMS postprocessing")
    parser.add_argument("--aug", action="store_true", help="Enable image augmentations like jumble-up, flips, rotations")
    parser.add_argument("--multi_scale", action="store_true", help="Enable multiscale.")
    args = parser.parse_args()
    main(args)
