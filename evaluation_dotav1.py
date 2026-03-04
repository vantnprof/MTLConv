import argparse
import importlib
import re
import sys
import types
from contextlib import contextmanager
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import yaml


_SHIMMED_MODULES: set[str] = set()


def _install_module_shim(module_name: str, as_package: bool = False, **attrs: object) -> None:
    mod = types.ModuleType(module_name)
    if as_package:
        mod.__path__ = []  # type: ignore[attr-defined]
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[module_name] = mod
    _SHIMMED_MODULES.add(module_name)


def _identity_block_class(name: str) -> type:
    class _IdentityBlock(torch.nn.Module):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__()
            self._id = torch.nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self._id(x)

    _IdentityBlock.__name__ = name
    return _IdentityBlock


def ensure_ultralytics_patch_shims() -> None:
    """
    Some local Ultralytics builds are patched to import extra `src.*` modules. Install
    lightweight runtime shims before importing Ultralytics so startup succeeds.
    """
    # Shim missing lowrank_channel_mtl package used by patched tasks.py.
    if "src.lowrank_channel_mtl" not in sys.modules:
        _install_module_shim("src.lowrank_channel_mtl", as_package=True)
    for module_name, class_name in (
        ("src.lowrank_channel_mtl.lowrank_channel_mtl_bottleneck", "LowRankChannelMTLConv"),
        ("src.lowrank_channel_mtl.lowrank_channel_mtl_c3k2", "LowRankChannelMTLConvC3k2"),
        ("src.lowrank_channel_mtl.lowrank_channel_mtl_sppf", "LowRankChannelMTLConvSPPF"),
        ("src.lowrank_channel_mtl.lowrank_channel_mtl_c2psa", "LowRankChannelMTLConvC2PSA"),
    ):
        if module_name not in sys.modules:
            _install_module_shim(module_name, **{class_name: _identity_block_class(class_name)})

    # Shim regularization hooks imported by patched trainer.py.
    if "src.regularization" not in sys.modules:
        _install_module_shim("src.regularization", as_package=True)
    if "src.regularization.low_rank_channel_mtl_regularization_loss" not in sys.modules:
        _install_module_shim(
            "src.regularization.low_rank_channel_mtl_regularization_loss",
            group_lasso_regularization=(lambda *args, **kwargs: 0.0),
        )
    reg_module = sys.modules["src.regularization"]
    setattr(reg_module, "do_clipping", (lambda *args, **kwargs: None))
    setattr(reg_module, "reset_optimizer_after_clipping", (lambda *args, **kwargs: None))

    # Avoid circular import path for custom C2PSA modules during Ultralytics startup.
    for module_name, class_name in (
        ("src.lowrank.lowrank_c2psa", "LowRankConv2dConvC2PSA"),
        ("src.mlconv.mlconv_c2psa", "MLconvC2PSA"),
        ("src.mtl.mtl_c2psa", "MTLC2PSA"),
    ):
        if module_name not in sys.modules:
            _install_module_shim(module_name, **{class_name: _identity_block_class(class_name)})

def _restore_real_module(module_name: str) -> None:
    # If module was shimmed, remove shim and import the real module from source tree.
    if module_name in _SHIMMED_MODULES:
        sys.modules.pop(module_name, None)
        _SHIMMED_MODULES.discard(module_name)
    importlib.import_module(module_name)


def register_custom_ultralytics_modules() -> None:
    """
    Register custom modules so Ultralytics can parse custom YAMLs and/or load custom checkpoints.
    """
    ensure_ultralytics_patch_shims()
    # Import Ultralytics tasks namespace where parse_model resolves module names.
    try:
        from ultralytics.nn import tasks as yolo_tasks
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Failed to import Ultralytics runtime. "
            "Please ensure your Ultralytics installation and custom module patches are available."
        ) from exc

    # Restore real C2PSA module implementations now that Ultralytics import cycle is resolved.
    for module_name in (
        "src.lowrank.lowrank_c2psa",
        "src.mlconv.mlconv_c2psa",
        "src.mtl.mtl_c2psa",
    ):
        try:
            _restore_real_module(module_name)
        except Exception:
            # Keep shim fallback if real import is unavailable.
            pass

    from src.lowrank.lowrank_bottleneck import LowRankConv2dConv
    from src.lowrank.lowrank_c2psa import LowRankConv2dConvC2PSA
    from src.lowrank.lowrank_c3k2 import LowRankConv2dConvC3k2
    from src.lowrank.lowrank_sppf import LowRankConv2dConvSPPF
    from src.mlconv.mlconv_bottleneck import MLconvConv
    from src.mlconv.mlconv_c2psa import MLconvC2PSA
    from src.mlconv.mlconv_c3k2 import MLconvC3k2
    from src.mlconv.mlconv_sppf import MLconvSPPF
    from src.mtl.mtl_bottleneck import MTLConv
    from src.mtl.mtl_c2psa import MTLC2PSA
    from src.mtl.mtl_c3k2 import MTLC3k2
    from src.mtl.mtl_sppf import MTLSPPF

    custom_modules = {
        "LowRankConv2dConv": LowRankConv2dConv,
        "LowRankConv2dConvC2PSA": LowRankConv2dConvC2PSA,
        "LowRankConv2dConvC3k2": LowRankConv2dConvC3k2,
        "LowRankConv2dConvSPPF": LowRankConv2dConvSPPF,
        "MLconvConv": MLconvConv,
        "MLconvC2PSA": MLconvC2PSA,
        "MLconvC3k2": MLconvC3k2,
        "MLconvSPPF": MLconvSPPF,
        "MTLConv": MTLConv,
        "MTLC2PSA": MTLC2PSA,
        "MTLC3k2": MTLC3k2,
        "MTLSPPF": MTLSPPF,
    }
    for name, cls in custom_modules.items():
        setattr(yolo_tasks, name, cls)


def extract_state_dict(ckpt_obj: object) -> Optional[OrderedDict]:
    if isinstance(ckpt_obj, OrderedDict):
        return ckpt_obj

    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "model_state_dict", "net"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], (dict, OrderedDict)):
                return OrderedDict(ckpt_obj[key])

        for key in ("ema", "model"):
            inner = ckpt_obj.get(key)
            if inner is not None and hasattr(inner, "state_dict"):
                return OrderedDict(inner.state_dict())
            if isinstance(inner, (dict, OrderedDict)):
                return OrderedDict(inner)

        if ckpt_obj and all(torch.is_tensor(v) for v in ckpt_obj.values()):
            return OrderedDict(ckpt_obj)

    if hasattr(ckpt_obj, "state_dict"):
        return OrderedDict(ckpt_obj.state_dict())  # type: ignore[no-any-return]

    return None


def strip_module_prefix(state_dict: OrderedDict) -> OrderedDict:
    if not state_dict:
        return state_dict
    if not all(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return OrderedDict((k[len("module."):], v) for k, v in state_dict.items())


def detect_method_from_state_dict(state_dict: OrderedDict) -> str:
    keys = state_dict.keys()
    if any(".mtl." in k or k.endswith(".U1") or k.endswith(".U2") or k.endswith(".U3") for k in keys):
        return "mtl"
    if any(".lowrank." in k or ".vertical_conv.weight" in k for k in keys):
        return "lowrank"
    if any(".mlconv." in k or k.endswith(".W1") or ".pointwise_in.weight" in k for k in keys):
        return "mlconv"
    return "vanilla"


def detect_method_from_text(text: str) -> Optional[str]:
    lower = text.lower()
    if "mlconv" in lower:
        return "mlconv"
    if "lowrank" in lower or re.search(r"lr\s*\[\s*k?\s*=", lower):
        return "lowrank"
    if "mtl" in lower:
        return "mtl"
    if "yolo" in lower:
        return "vanilla"
    return None


def parse_rank_from_name(name: str, method: str) -> Optional[int]:
    patterns: List[str]
    if method == "lowrank":
        patterns = [r"\[K\s*=\s*(\d+)\]", r"\bK\s*=\s*(\d+)\b", r"\[R\s*=\s*(\d+)\]"]
    elif method == "mlconv":
        patterns = [r"\[R\s*=\s*(\d+)\]", r"\bR\s*=\s*(\d+)\b", r"\[K\s*=\s*(\d+)\]"]
    else:
        patterns = [r"\[K\s*=\s*(\d+)\]", r"\[R\s*=\s*(\d+)\]", r"\b(?:K|R)\s*=\s*(\d+)\b"]

    for pattern in patterns:
        match = re.search(pattern, name, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def infer_rank_from_state_dict(state_dict: OrderedDict, method: str) -> Optional[int]:
    if method == "lowrank":
        ranks = {int(v.shape[0]) for k, v in state_dict.items() if ".vertical_conv.weight" in k}
        if len(ranks) == 1:
            return next(iter(ranks))
        return None

    if method == "mlconv":
        # Legacy separable format
        ranks = {int(v.shape[0]) for k, v in state_dict.items() if k.endswith(".pointwise_in.weight")}
        if len(ranks) == 1:
            return next(iter(ranks))
        ranks = {int(v.shape[1]) for k, v in state_dict.items() if k.endswith(".pointwise_out.weight")}
        if len(ranks) == 1:
            return next(iter(ranks))

        # Tensorized format: infer rank from W3 and corresponding BN channels in wrapper.
        for k, w3 in state_dict.items():
            if not k.endswith(".mlconv.W3"):
                continue
            wrapper = k[: -len(".mlconv.W3")]
            bn_key = f"{wrapper}.bn.weight"
            bn_weight = state_dict.get(bn_key)
            if bn_weight is None:
                continue
            out_channels = int(bn_weight.shape[0])
            if out_channels > 0 and int(w3.shape[0]) % out_channels == 0:
                rank = int(w3.shape[0]) // out_channels
                if rank > 0:
                    return rank
        return None

    return None


@contextmanager
def temporary_rank_argv(rank: Optional[int], enabled: bool = True):
    if (not enabled) or rank is None:
        yield
        return
    original = list(sys.argv)
    sys.argv = list(sys.argv) + ["--rank", str(int(rank))]
    try:
        yield
    finally:
        sys.argv = original


def patch_missing_rank_attributes(model: torch.nn.Module, method: str, rank_hint: Optional[int]) -> Optional[int]:
    resolved_rank = rank_hint
    for module in model.modules():
        cls = module.__class__.__name__

        if cls == "LowRankConv2d":
            if not hasattr(module, "rank") or getattr(module, "rank", None) is None:
                inferred = None
                vertical = getattr(module, "vertical_conv", None)
                if isinstance(vertical, torch.nn.Conv2d):
                    inferred = int(vertical.out_channels)
                if inferred is None:
                    inferred = rank_hint
                if inferred is not None:
                    setattr(module, "rank", int(inferred))
                    resolved_rank = int(inferred) if resolved_rank is None else resolved_rank

        if cls == "MLConv":
            # Backward compatibility: legacy MLConv checkpoints may not have `is_ml`.
            if not hasattr(module, "is_ml"):
                has_legacy = all(hasattr(module, name) for name in ("pointwise_in", "depthwise", "pointwise_out"))
                has_tensorized = all(hasattr(module, name) for name in ("W1", "W2", "W3"))
                if has_legacy:
                    setattr(module, "is_ml", False)
                    if not hasattr(module, "impl"):
                        setattr(
                            module,
                            "impl",
                            torch.nn.Sequential(module.pointwise_in, module.depthwise, module.pointwise_out),
                        )
                elif has_tensorized:
                    setattr(module, "is_ml", True)

            if not hasattr(module, "rank") or getattr(module, "rank", None) is None:
                inferred = None
                pointwise = getattr(module, "pointwise_in", None)
                if isinstance(pointwise, torch.nn.Conv2d):
                    inferred = int(pointwise.out_channels)
                w3 = getattr(module, "W3", None)
                out_channels = getattr(module, "out_channels", None)
                if inferred is None and isinstance(w3, torch.Tensor) and isinstance(out_channels, int) and out_channels > 0:
                    if int(w3.shape[0]) % out_channels == 0:
                        inferred = int(w3.shape[0]) // out_channels
                if inferred is None:
                    inferred = rank_hint
                if inferred is not None:
                    setattr(module, "rank", int(inferred))
                    resolved_rank = int(inferred) if resolved_rank is None else resolved_rank
    return resolved_rank


def extract_model_hint_from_checkpoint(ckpt_obj: object) -> Optional[str]:
    if not isinstance(ckpt_obj, dict):
        return None

    for args_key in ("train_args", "args"):
        args_dict = ckpt_obj.get(args_key)
        if isinstance(args_dict, dict):
            model_hint = args_dict.get("model")
            if isinstance(model_hint, str) and model_hint.strip():
                return model_hint
    return None


def read_yaml_field(path: Path, field: str) -> Optional[str]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            content = yaml.safe_load(f) or {}
        value = content.get(field)
        if isinstance(value, str) and value.strip():
            return value
    except Exception:
        return None
    return None


def resolve_hint_path(
    hint: Optional[str],
    checkpoint_path: Path,
    args_file_path: Optional[Path],
) -> Optional[Path]:
    if not hint:
        return None

    hint_path = Path(hint)
    candidates: List[Path] = []
    if hint_path.is_absolute():
        candidates.append(hint_path)
    else:
        if args_file_path is not None:
            candidates.append((args_file_path.parent / hint_path).resolve())
        candidates.append((Path.cwd() / hint_path).resolve())
        candidates.append((checkpoint_path.parent / hint_path).resolve())
        candidates.append((checkpoint_path.parent.parent / hint_path).resolve())

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def candidate_model_configs(method: str, config_dir: Path) -> List[Path]:
    if method == "vanilla":
        patterns = ["yolo11x-obb.yaml"]
    elif method == "lowrank":
        patterns = ["yolo11x-obb_lowrank.yaml"]
    elif method == "mlconv":
        patterns = ["yolo11x-obb_mlconv*.yaml"]
    elif method == "mtl":
        patterns = ["yolo11x-obb_mtl*.yaml", "yolo11x_mtl*.yaml"]
    else:
        patterns = ["yolo11x-obb.yaml"]

    out: List[Path] = []
    for pattern in patterns:
        out.extend(sorted(config_dir.glob(pattern)))
    return out


def load_checkpoint_object(checkpoint_path: Path) -> object:
    try:
        return torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(checkpoint_path), map_location="cpu")


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def to_float(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return float(value.item())
    if isinstance(value, (float, int)):
        return float(value)
    return None


def filter_metrics(results_dict: Dict[str, object]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in results_dict.items():
        f = to_float(v)
        if f is not None:
            out[k] = f
    return out


def print_key_metrics(metrics: Dict[str, float]) -> None:
    preferred_keys = [
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "fitness",
    ]

    printed = set()
    for key in preferred_keys:
        if key in metrics:
            print(f"{key}: {metrics[key]:.6f}")
            printed.add(key)

    # Print any remaining scalar metrics for completeness.
    for key in sorted(metrics.keys()):
        if key in printed:
            continue
        if key.startswith("metrics/") and not key.endswith("_loss"):
            print(f"{key}: {metrics[key]:.6f}")


def load_model_with_fallback(
    checkpoint_path: Path,
    method: str,
    model_config: Optional[str],
    rank_hint: Optional[int],
) -> Tuple["YOLO", str, Optional[Path], Optional[str]]:  # type: ignore[name-defined]
    from ultralytics import YOLO

    # Try direct .pt loading first (most reliable when environment matches training env).
    try:
        model = YOLO(str(checkpoint_path), task="detect")
        detected = detect_method_from_state_dict(OrderedDict(model.model.state_dict()))
        resolved_method = method
        if resolved_method == "auto" or (resolved_method == "vanilla" and detected != "vanilla"):
            resolved_method = detected
        return model, resolved_method, None, "direct_checkpoint"
    except Exception as first_exc:  # noqa: BLE001
        print(f"Direct checkpoint loading failed: {first_exc}")

    ckpt_obj = load_checkpoint_object(checkpoint_path)
    state_dict = extract_state_dict(ckpt_obj)
    if state_dict is None:
        raise RuntimeError("Could not extract state_dict from checkpoint for fallback loading.")
    state_dict = strip_module_prefix(state_dict)

    inferred_method = detect_method_from_state_dict(state_dict)
    resolved_method = method if method != "auto" else inferred_method
    if rank_hint is None and resolved_method in ("lowrank", "mlconv"):
        rank_hint = infer_rank_from_state_dict(state_dict, resolved_method)

    args_file_path: Optional[Path] = None
    # Typical Ultralytics run layout: <run_dir>/weights/best.pt and <run_dir>/args.yaml
    if checkpoint_path.parent.name == "weights":
        args_candidate = checkpoint_path.parent.parent / "args.yaml"
        if args_candidate.exists():
            args_file_path = args_candidate
    else:
        args_candidate = checkpoint_path.parent / "args.yaml"
        if args_candidate.exists():
            args_file_path = args_candidate

    ckpt_model_hint = extract_model_hint_from_checkpoint(ckpt_obj)
    args_model_hint = read_yaml_field(args_file_path, "model") if args_file_path else None
    explicit_model_hint = model_config

    config_candidates: List[Path] = []
    for hint in (explicit_model_hint, ckpt_model_hint, args_model_hint):
        resolved = resolve_hint_path(hint, checkpoint_path=checkpoint_path, args_file_path=args_file_path)
        if resolved is not None:
            config_candidates.append(resolved)

    # Add method-based defaults/candidates.
    config_dir = (Path(__file__).resolve().parent / "src" / "yolo11" / "config").resolve()
    config_candidates.extend(candidate_model_configs(resolved_method, config_dir=config_dir))

    # Deduplicate while preserving order.
    unique_candidates: List[Path] = []
    seen = set()
    for candidate in config_candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)

    if not unique_candidates:
        raise RuntimeError(
            "No candidate model config found for fallback loading. "
            "Please pass --model_config explicitly."
        )

    # Try strict loading first.
    strict_errors: List[str] = []
    for cfg in unique_candidates:
        if not cfg.exists():
            continue
        try:
            with temporary_rank_argv(rank_hint, enabled=resolved_method in ("lowrank", "mlconv")):
                model = YOLO(str(cfg), task="detect")
            model.model.load_state_dict(state_dict, strict=True)
            return model, resolved_method, cfg, "state_dict_strict"
        except Exception as exc:  # noqa: BLE001
            strict_errors.append(f"{cfg}: {exc}")

    # Then try non-strict and pick the best mismatch score.
    best = None
    best_score = None
    for cfg in unique_candidates:
        if not cfg.exists():
            continue
        try:
            with temporary_rank_argv(rank_hint, enabled=resolved_method in ("lowrank", "mlconv")):
                model = YOLO(str(cfg), task="detect")
            incompatible = model.model.load_state_dict(state_dict, strict=False)
            score = len(incompatible.missing_keys) + len(incompatible.unexpected_keys)
            if best_score is None or score < best_score:
                best_score = score
                best = (model, cfg, incompatible)
        except Exception:
            continue

    if best is None:
        error_preview = "\n".join(strict_errors[:5])
        raise RuntimeError(
            "Fallback loading failed for all candidate configs.\n"
            f"First strict-load errors:\n{error_preview}"
        )

    model, cfg, incompatible = best
    print(
        "Warning: using non-strict state_dict loading "
        f"(missing={len(incompatible.missing_keys)}, unexpected={len(incompatible.unexpected_keys)})."
    )
    print(f"Selected fallback config: {cfg}")
    return model, resolved_method, cfg, "state_dict_non_strict"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DOTAv1 checkpoints (vanilla/lowrank/mlconv/mtl).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt/.pth).")
    parser.add_argument("--data", type=str, default="src/yolo11/data/dotav1.yaml", help="DOTAv1 data YAML path.")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="Dataset split to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--batch", type=int, default=8, help="Validation batch size.")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers.")
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=["auto", "vanilla", "lowrank", "mlconv", "mtl"],
        help="Checkpoint method. Use auto to infer.",
    )
    parser.add_argument("--model_config", type=str, default=None, help="Optional model YAML path for fallback loading.")
    parser.add_argument("--rank", type=int, default=None, help="Optional rank for lowrank/mlconv. If omitted, inferred from checkpoint name/state_dict.")
    parser.add_argument("--conf", type=float, default=0.7, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.2, help="IoU threshold.")
    parser.add_argument("--nms", action="store_true", help="Enable NMS postprocessing.")
    parser.add_argument("--half", action="store_true", help="Use FP16 during validation when supported.")
    parser.add_argument("--plots", action="store_true", help="Save validation plots.")
    parser.add_argument("--save_json", action="store_true", help="Save COCO-style json results when supported.")
    parser.add_argument("--project", type=str, default=None, help="Optional output project directory for Ultralytics val artifacts.")
    parser.add_argument("--name", type=str, default=None, help="Optional run name for Ultralytics val artifacts.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.lower() == "gpu":
        args.device = "cuda"

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Infer method from name as a lightweight first-pass when auto mode is used.
    method = args.method
    if method == "auto":
        method_from_name = detect_method_from_text(checkpoint_path.name)
        method = method_from_name if method_from_name in ("lowrank", "mlconv", "mtl") else "auto"
    rank_hint = args.rank if args.rank is not None else parse_rank_from_name(checkpoint_path.name, method)

    register_custom_ultralytics_modules()

    model, resolved_method, resolved_config, load_mode = load_model_with_fallback(
        checkpoint_path=checkpoint_path,
        method=method,
        model_config=args.model_config,
        rank_hint=rank_hint,
    )
    if rank_hint is None:
        rank_hint = parse_rank_from_name(checkpoint_path.name, resolved_method)
    if rank_hint is None and resolved_method in ("lowrank", "mlconv"):
        rank_hint = infer_rank_from_state_dict(OrderedDict(model.model.state_dict()), resolved_method)
    rank_hint = patch_missing_rank_attributes(model.model, method=resolved_method, rank_hint=rank_hint)

    val_kwargs = {
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "conf": args.conf,
        "iou": args.iou,
        "nms": args.nms,
        "half": args.half,
        "plots": args.plots,
        "save_json": args.save_json,
    }
    if args.project:
        val_kwargs["project"] = args.project
    if args.name:
        val_kwargs["name"] = args.name

    metrics_obj = model.val(**val_kwargs)
    results_dict = getattr(metrics_obj, "results_dict", {}) or {}
    scalar_metrics = filter_metrics(results_dict)

    total_params, trainable_params = count_parameters(model.model)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Resolved method: {resolved_method}")
    if rank_hint is not None:
        print(f"Resolved rank: {rank_hint}")
    print(f"Load mode: {load_mode}")
    if resolved_config is not None:
        print(f"Resolved config: {resolved_config}")
    print(f"Data: {args.data} | Split: {args.split}")
    print(f"Parameters: total={total_params:,} | trainable={trainable_params:,}")
    print_key_metrics(scalar_metrics)

    speed = getattr(metrics_obj, "speed", None)
    if isinstance(speed, dict):
        speed_items = []
        for key in ("preprocess", "inference", "loss", "postprocess"):
            val = speed.get(key, None)
            if val is not None:
                speed_items.append(f"{key}={float(val):.3f}ms")
        if speed_items:
            print("Speed: " + " | ".join(speed_items))


if __name__ == "__main__":
    main()
