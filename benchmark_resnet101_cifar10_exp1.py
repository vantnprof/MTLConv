import argparse
import csv
import json
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from evaluation_cifar10 import build_model, extract_state_dict, load_checkpoint_into_model, strip_module_prefix
from speedup_cifar10 import DEFAULT_MTL_T3_REPLACES, DEFAULT_MTL_T15_REPLACES, DEFAULT_MTL_T42_REPLACES
from utils.computation import calculate_model_multiplications
from utils.replacement_selection import (
    compute_normalized_effective_rank,
    select_checkpoint_conv_layers_by_metric,
)


DEFAULT_EXPECTED_PARAMS_CSV = "result/cifar10/conf_acc_param_cifar10_v2.csv"
DEFAULT_RESULTS_CSV = "result/cifar10/resnet101_exp1_cost_runtime.csv"
DEFAULT_RESULTS_JSON = "result/cifar10/resnet101_exp1_cost_runtime.json"
DEFAULT_RESULTS_TEX = "result/cifar10/resnet101_exp1_cost_runtime.tex"


@dataclass(frozen=True)
class RowSpec:
    key: str
    display_label: str
    method: str
    replaces: Optional[List[str]] = None
    tau: Optional[float] = None
    expected_name_exact: Optional[str] = None
    expected_name_prefix: Optional[str] = None
    checkpoint_candidates: Tuple[str, ...] = ()


ROW_SPECS: Tuple[RowSpec, ...] = (
    RowSpec(
        key="baseline",
        display_label="Baseline",
        method="vanilla",
        expected_name_exact="ResNet101-CIFAR10",
        checkpoint_candidates=(
            "output/best_Resnet101-CIFAR10_model.pth",
            "checkpoints/cifar10/best_Resnet101-CIFAR10_model.pth",
            "output/Resnet101-CIFAR10_model.pth",
        ),
    ),
    RowSpec(
        key="dmtl_t42",
        display_label="D-MTL T=42",
        method="mtl",
        replaces=list(DEFAULT_MTL_T42_REPLACES),
        expected_name_exact="D-MTL[T=42]-ResNet101-CIFAR10",
    ),
    RowSpec(
        key="dmtl_t15",
        display_label="D-MTL T=15",
        method="mtl",
        replaces=list(DEFAULT_MTL_T15_REPLACES),
        expected_name_exact="D-MTL[T=15]-ResNet101-CIFAR10",
    ),
    RowSpec(
        key="dmtl_t3",
        display_label="D-MTL T=3",
        method="mtl",
        replaces=list(DEFAULT_MTL_T3_REPLACES),
        expected_name_exact="D-MTL[T=3]-ResNet101-CIFAR10",
    ),
    RowSpec(
        key="rkmtl_tau_0p3",
        display_label="Rk-MTL tau=0.3",
        method="rkmtl",
        tau=0.3,
        expected_name_prefix="Rk-MTL[tau=0.3,",
        checkpoint_candidates=(
            "output/best_Rk-MTL[tau=0.3]-Resnet101-CIFAR10_model.pth",
            "output/Rk-MTL[tau=0.3]-Resnet101-CIFAR10_model.pth",
        ),
    ),
)


def _first_existing_path(candidates: Sequence[str]) -> Optional[Path]:
    for candidate in candidates:
        path = Path(candidate).expanduser().resolve()
        if path.exists():
            return path
    return None


def _load_checkpoint_object(path: str) -> object:
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.inference_mode()
def _materialize_model_for_input(
    model: nn.Module,
    image_size: int,
    batch_size: int = 1,
) -> None:
    was_training = model.training
    try:
        model.eval()
        first_param = next(model.parameters(), None)
        first_buffer = next(model.buffers(), None)
        if first_param is not None:
            device = first_param.device
            dtype = first_param.dtype if first_param.is_floating_point() else torch.float32
        elif first_buffer is not None:
            device = first_buffer.device
            dtype = first_buffer.dtype if first_buffer.is_floating_point() else torch.float32
        else:
            device = torch.device("cpu")
            dtype = torch.float32
        dummy_input = torch.randn(batch_size, 3, image_size, image_size, device=device, dtype=dtype)
        _ = model(dummy_input)
    finally:
        model.train(was_training)


def _format_params_m(params: int) -> str:
    return f"{params / 1e6:.2f}"


def _format_gmacs(macs: int) -> str:
    return f"{macs / 1e9:.3f}"


def _format_latency_ms(latency_ms: float) -> str:
    return f"{latency_ms:.3f}"


def _format_delta_pct(value: Optional[float]) -> str:
    if value is None:
        return "--"
    return f"{value:+.2f}%"


def _load_expected_param_rows(csv_path: Path) -> Dict[str, int]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        out: Dict[str, int] = {}
        for row in reader:
            name = str(row["Name"]).strip()
            num_params = int(str(row["num_params"]).strip())
            out[name] = num_params
    if not out:
        raise ValueError(f"No parameter rows found in {csv_path}")
    return out


def _resolve_expected_params(spec: RowSpec, expected_rows: Dict[str, int]) -> Tuple[str, int]:
    if spec.expected_name_exact is not None:
        if spec.expected_name_exact not in expected_rows:
            raise KeyError(f"Missing exact expected row '{spec.expected_name_exact}' in parameter CSV.")
        return spec.expected_name_exact, expected_rows[spec.expected_name_exact]

    if spec.expected_name_prefix is not None:
        matches = [(name, value) for name, value in expected_rows.items() if name.startswith(spec.expected_name_prefix)]
        if len(matches) != 1:
            raise KeyError(
                f"Expected exactly one row with prefix '{spec.expected_name_prefix}' in parameter CSV, found {len(matches)}."
            )
        return matches[0]

    raise ValueError(f"Row spec '{spec.key}' does not define an expected parameter lookup.")


def _classify_reference_match(
    params_pre_materialization: int,
    params_post_materialization: int,
    reference_params: int,
) -> Tuple[str, int]:
    if params_post_materialization == reference_params:
        return "exact_post_materialization", params_post_materialization - reference_params
    if params_pre_materialization == reference_params:
        return "exact_pre_materialization", params_post_materialization - reference_params
    if abs(params_post_materialization - reference_params) <= 1000:
        return "close_post_materialization", params_post_materialization - reference_params
    if int(round(params_post_materialization, -4)) == reference_params:
        return "rounded_to_10k_post_materialization", params_post_materialization - reference_params
    return "mismatch", params_post_materialization - reference_params


def _select_rkmtl_replaces_from_checkpoint(
    arch: str,
    num_classes: int,
    checkpoint_path: str,
    tau: float,
    image_size: int,
) -> List[str]:
    base_model = build_model(
        arch=arch,
        num_classes=num_classes,
        method="vanilla",
        rank=None,
        replaces=None,
        mlconv_format=None,
    )
    _ = image_size
    eligible_module_names = [
        module_name
        for module_name, module in base_model.named_modules()
        if isinstance(module, nn.Conv2d) and module.kernel_size != (1, 1)
    ]
    selected_names, _, _, _ = select_checkpoint_conv_layers_by_metric(
        checkpoint_path=checkpoint_path,
        eligible_module_names=eligible_module_names,
        threshold=float(tau),
        metric_fn=compute_normalized_effective_rank,
        skip_1x1=True,
    )
    return list(selected_names)


def _build_rkmtl_model_from_checkpoint(
    arch: str,
    num_classes: int,
    checkpoint_path: str,
    image_size: int,
) -> Tuple[nn.Module, List[str], str]:
    state_dict = strip_module_prefix(extract_state_dict(_load_checkpoint_object(checkpoint_path)))
    model, _, replaces, _ = load_checkpoint_into_model(
        arch=arch,
        num_classes=num_classes,
        method="mtl",
        state_dict=state_dict,
        rank=None,
        replaces=None,
        image_size=image_size,
        mlconv_format=None,
    )
    if not replaces:
        raise ValueError(f"Could not infer Rk-MTL replace list from checkpoint: {checkpoint_path}")
    return model, list(replaces), "rkmtl_checkpoint"


def _build_model_for_row(
    spec: RowSpec,
    arch: str,
    num_classes: int,
    image_size: int,
    baseline_selection_checkpoint: Optional[str],
) -> Tuple[nn.Module, List[str], str]:
    if spec.method == "vanilla":
        model = build_model(
            arch=arch,
            num_classes=num_classes,
            method="vanilla",
            rank=None,
            replaces=None,
            mlconv_format=None,
        )
        return model, [], "architecture_only"

    if spec.method == "mtl":
        assert spec.replaces is not None
        model = build_model(
            arch=arch,
            num_classes=num_classes,
            method="mtl",
            rank=None,
            replaces=list(spec.replaces),
            mlconv_format=None,
        )
        return model, list(spec.replaces), "architecture_only"

    if spec.method == "rkmtl":
        checkpoint_path = _first_existing_path(spec.checkpoint_candidates)
        if checkpoint_path is not None:
            return _build_rkmtl_model_from_checkpoint(
                arch=arch,
                num_classes=num_classes,
                checkpoint_path=str(checkpoint_path),
                image_size=image_size,
            )

        if baseline_selection_checkpoint is None:
            raise FileNotFoundError(
                "Rk-MTL checkpoint was not found, and no vanilla selection checkpoint is available "
                "to rebuild the tau=0.3 architecture."
            )
        if spec.tau is None:
            raise ValueError("Rk-MTL row is missing tau.")
        replaces = _select_rkmtl_replaces_from_checkpoint(
            arch=arch,
            num_classes=num_classes,
            checkpoint_path=baseline_selection_checkpoint,
            tau=spec.tau,
            image_size=image_size,
        )
        model = build_model(
            arch=arch,
            num_classes=num_classes,
            method="mtl",
            rank=None,
            replaces=replaces,
            mlconv_format=None,
        )
        return model, replaces, "selection_checkpoint"

    raise ValueError(f"Unsupported row method '{spec.method}'.")


@torch.inference_mode()
def _measure_latency_ms(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    image_size: int,
    warmup_iters: int,
    repeat_loops: int,
    inner_iters: int,
) -> Dict[str, float]:
    if batch_size <= 0:
        raise ValueError("--batch_size must be > 0")
    if warmup_iters < 0:
        raise ValueError("--warmup_iters must be >= 0")
    if repeat_loops <= 0:
        raise ValueError("--repeat_loops must be > 0")
    if inner_iters <= 0:
        raise ValueError("--inner_iters must be > 0")

    is_cuda = device.type == "cuda"
    model = model.to(device)
    model.eval()
    dummy_input = torch.randn(batch_size, 3, image_size, image_size, device=device)

    for _ in range(warmup_iters):
        _ = model(dummy_input)
    if is_cuda:
        torch.cuda.synchronize()

    measurements_ms: List[float] = []
    for _ in range(repeat_loops):
        if is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start_event.record()
            for _ in range(inner_iters):
                _ = model(dummy_input)
            end_event.record()
            torch.cuda.synchronize()
            elapsed_ms = float(start_event.elapsed_time(end_event)) / float(inner_iters)
        else:
            start = time.perf_counter()
            for _ in range(inner_iters):
                _ = model(dummy_input)
            elapsed_ms = (time.perf_counter() - start) * 1000.0 / float(inner_iters)
        measurements_ms.append(elapsed_ms)

    mean_ms = statistics.mean(measurements_ms)
    std_ms = statistics.stdev(measurements_ms) if len(measurements_ms) > 1 else 0.0
    median_ms = statistics.median(measurements_ms)
    min_ms = min(measurements_ms)
    max_ms = max(measurements_ms)
    return {
        "mean_ms": float(mean_ms),
        "std_ms": float(std_ms),
        "median_ms": float(median_ms),
        "min_ms": float(min_ms),
        "max_ms": float(max_ms),
        "batch_size": float(batch_size),
        "per_sample_mean_ms": float(mean_ms / batch_size),
        "num_measurements": float(len(measurements_ms)),
    }


def _render_tex_table(rows: List[Dict[str, object]]) -> str:
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Config & Params (M) & $\Delta$Params & GMACs & $\Delta$MACs & Latency (ms) & $\Delta$Latency \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Exp. 1 -- ResNet-101 / CIFAR-10 (32x32)}} \\",
    ]
    for row in rows:
        lines.append(
            f"{row['config']} & {row['params_m_display']} & {row['delta_params_display']} & "
            f"{row['gmacs_display']} & {row['delta_macs_display']} & "
            f"{row['latency_display']} & {row['delta_latency_display']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Exp. 1 (ResNet-101 / CIFAR-10) and export a paper-style cost table. "
            "The script measures exact parameter counts, GMACs, and latency for the baseline, "
            "D-MTL T={42,15,3}, and Rk-MTL tau=0.3."
        )
    )
    parser.add_argument("--arch", type=str, default="resnet101")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--warmup_iters", type=int, default=200)
    parser.add_argument("--repeat_loops", type=int, default=60)
    parser.add_argument("--inner_iters", type=int, default=50)
    parser.add_argument("--cpu_threads", type=int, default=None)
    parser.add_argument("--cudnn_benchmark", action="store_true")
    parser.add_argument("--expected_params_csv", type=str, default=DEFAULT_EXPECTED_PARAMS_CSV)
    parser.add_argument("--output_csv", type=str, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--output_json", type=str, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--output_tex", type=str, default=DEFAULT_RESULTS_TEX)
    parser.add_argument(
        "--selection_checkpoint",
        type=str,
        default=None,
        help=(
            "Optional vanilla checkpoint used to rebuild the Rk-MTL tau=0.3 architecture when the "
            "trained Rk-MTL checkpoint is unavailable. If omitted, the script auto-discovers a baseline checkpoint."
        ),
    )
    parser.add_argument(
        "--strict_params",
        action="store_true",
        default=False,
        help=(
            "Fail if the measured parameter count disagrees materially with "
            "result/cifar10/conf_acc_param_cifar10_v2.csv. "
            "By default the CSV is treated as a soft reference because its D-MTL/Rk-MTL rows are not fully exact."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    if args.cpu_threads is not None:
        torch.set_num_threads(int(args.cpu_threads))
        if hasattr(torch, "set_num_interop_threads"):
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

    if device.type == "cuda" and args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True

    expected_params_csv = Path(args.expected_params_csv).expanduser().resolve()
    expected_rows = _load_expected_param_rows(expected_params_csv)

    baseline_selection_checkpoint = args.selection_checkpoint
    if baseline_selection_checkpoint is None:
        auto_ckpt = _first_existing_path(ROW_SPECS[0].checkpoint_candidates)
        baseline_selection_checkpoint = str(auto_ckpt) if auto_ckpt is not None else None

    results: List[Dict[str, object]] = []
    baseline_params: Optional[int] = None
    baseline_macs: Optional[int] = None
    baseline_latency_ms: Optional[float] = None

    for spec in ROW_SPECS:
        model, replaces, source_kind = _build_model_for_row(
            spec=spec,
            arch=args.arch,
            num_classes=args.num_classes,
            image_size=args.image_size,
            baseline_selection_checkpoint=baseline_selection_checkpoint,
        )

        params_pre_materialization, trainable_params_pre_materialization = _count_parameters(model)
        _materialize_model_for_input(model, image_size=args.image_size, batch_size=1)
        total_params, trainable_params = _count_parameters(model)
        macs = int(round(calculate_model_multiplications(model, input_shape=(1, 3, args.image_size, args.image_size))))
        latency = _measure_latency_ms(
            model=model,
            device=device,
            batch_size=args.batch_size,
            image_size=args.image_size,
            warmup_iters=args.warmup_iters,
            repeat_loops=args.repeat_loops,
            inner_iters=args.inner_iters,
        )

        expected_name, expected_params = _resolve_expected_params(spec, expected_rows)
        reference_status, reference_gap = _classify_reference_match(
            params_pre_materialization=params_pre_materialization,
            params_post_materialization=total_params,
            reference_params=expected_params,
        )
        if reference_status == "mismatch":
            message = (
                f"{spec.display_label}: post-materialization params {total_params:,} do not align with "
                f"reference {expected_params:,} from {expected_params_csv.name} ({expected_name})"
            )
            if args.strict_params:
                raise ValueError(message)
            print(f"WARNING: {message}")
        elif reference_status != "exact_post_materialization":
            print(
                f"NOTE: {spec.display_label}: measured params {total_params:,}, "
                f"reference {expected_params:,}, status={reference_status}."
            )

        if baseline_params is None:
            baseline_params = total_params
        if baseline_macs is None:
            baseline_macs = macs
        if baseline_latency_ms is None:
            baseline_latency_ms = latency["mean_ms"]
        assert baseline_params is not None
        assert baseline_macs is not None
        assert baseline_latency_ms is not None

        delta_params_pct = None if spec.key == "baseline" else (100.0 * (total_params - baseline_params) / baseline_params)
        delta_macs_pct = None if spec.key == "baseline" else (100.0 * (macs - baseline_macs) / baseline_macs)
        delta_latency_pct = None if spec.key == "baseline" else (
            100.0 * (latency["mean_ms"] - baseline_latency_ms) / baseline_latency_ms
        )

        results.append(
            {
                "config": spec.display_label,
                "method": spec.method,
                "params": total_params,
                "trainable_params": trainable_params,
                "params_pre_materialization": params_pre_materialization,
                "trainable_params_pre_materialization": trainable_params_pre_materialization,
                "params_m": total_params / 1e6,
                "params_m_display": _format_params_m(total_params),
                "delta_params_pct": delta_params_pct,
                "delta_params_display": _format_delta_pct(delta_params_pct),
                "gmacs": macs / 1e9,
                "gmacs_display": _format_gmacs(macs),
                "macs": macs,
                "delta_macs_pct": delta_macs_pct,
                "delta_macs_display": _format_delta_pct(delta_macs_pct),
                "latency_mean_ms": latency["mean_ms"],
                "latency_display": _format_latency_ms(latency["mean_ms"]),
                "delta_latency_pct": delta_latency_pct,
                "delta_latency_display": _format_delta_pct(delta_latency_pct),
                "latency_std_ms": latency["std_ms"],
                "latency_median_ms": latency["median_ms"],
                "latency_per_sample_mean_ms": latency["per_sample_mean_ms"],
                "latency_min_ms": latency["min_ms"],
                "latency_max_ms": latency["max_ms"],
                "batch_size": args.batch_size,
                "device": str(device),
                "resolved_replaces_count": len(replaces),
                "resolved_replaces": replaces,
                "source_kind": source_kind,
                "expected_name": expected_name,
                "expected_params": expected_params,
                "reference_status": reference_status,
                "reference_gap": reference_gap,
            }
        )

    csv_output = Path(args.output_csv).expanduser().resolve()
    json_output = Path(args.output_json).expanduser().resolve()
    tex_output = Path(args.output_tex).expanduser().resolve()
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    tex_output.parent.mkdir(parents=True, exist_ok=True)

    with csv_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "config",
                "method",
                "params",
                "params_pre_materialization",
                "params_m",
                "delta_params_pct",
                "macs",
                "gmacs",
                "delta_macs_pct",
                "latency_mean_ms",
                "delta_latency_pct",
                "latency_std_ms",
                "latency_median_ms",
                "latency_per_sample_mean_ms",
                "latency_min_ms",
                "latency_max_ms",
                "batch_size",
                "device",
                "resolved_replaces_count",
                "resolved_replaces",
                "source_kind",
                "expected_name",
                "expected_params",
                "reference_status",
                "reference_gap",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    **row,
                    "resolved_replaces": json.dumps(row["resolved_replaces"]),
                }
            )

    metadata = {
        "script": "benchmark_resnet101_cifar10_exp1.py",
        "arch": args.arch,
        "num_classes": args.num_classes,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "selection_checkpoint": baseline_selection_checkpoint,
        "expected_params_csv": str(expected_params_csv),
        "gmacs_definition": "GMACs are theoretical forward-pass multiplication counts per sample, reported in billions.",
        "latency_definition": "Latency is the measured mean forward-pass inference time per batch in milliseconds.",
        "results": results,
    }
    json_output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tex_output.write_text(_render_tex_table(results), encoding="utf-8")

    print(f"Saved CSV:  {csv_output}")
    print(f"Saved JSON: {json_output}")
    print(f"Saved TeX:  {tex_output}")
    print()
    for row in results:
        print(
            f"{row['config']}: Params={row['params_m_display']}M, "
            f"DeltaParams={row['delta_params_display']}, "
            f"GMACs={row['gmacs_display']}, "
            f"DeltaMACs={row['delta_macs_display']}, "
            f"Latency={row['latency_mean_ms']:.4f}±{row['latency_std_ms']:.4f} ms, "
            f"DeltaLatency={row['delta_latency_display']}, "
            f"Ref={row['reference_status']}"
        )


if __name__ == "__main__":
    main()
