import argparse
import csv
import json
import platform
import re
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import yaml

from evaluation_dotav1 import count_parameters, register_custom_ultralytics_modules
from train_yolo11 import build_training_model, initialize_lazy_mtl_parameters, load_weights_into_model
from utils.computation import calculate_model_multiplications


DEFAULT_WEIGHTS = "checkpoints/dotav1/best_YOLO11x-DOTAv1.pt"
DEFAULT_SELECTION_CHECKPOINT = "checkpoints/dotav1/best_YOLO11x-DOTAv1.pt"
DEFAULT_EXACT_PARAMS_CSV = "result/dotav1/map_param_dotav1.csv"
DEFAULT_ROUNDED_PARAMS_CSV = "result/dotav1/map_param_dotav1_v2.csv"
DEFAULT_RESULTS_CSV = "result/dotav1/yolo11x_exp2_cost_runtime.csv"
DEFAULT_RESULTS_JSON = "result/dotav1/yolo11x_exp2_cost_runtime.json"
DEFAULT_RESULTS_TEX = "result/dotav1/yolo11x_exp2_cost_runtime.tex"


@dataclass(frozen=True)
class RowSpec:
    key: str
    display_label: str
    method: str
    model_config: str
    expected_source: str
    expected_name_exact: Optional[str] = None
    expected_name_prefix: Optional[str] = None
    tau: Optional[float] = None


ROW_SPECS: Tuple[RowSpec, ...] = (
    RowSpec(
        key="baseline",
        display_label="Baseline",
        method="vanilla",
        model_config="src/yolo11/config/yolo11x-obb.yaml",
        expected_source="exact",
        expected_name_exact="YOLO11x-DOTAv1",
    ),
    RowSpec(
        key="dmtl_t17",
        display_label="D-MTL T=17",
        method="mtl",
        model_config="src/yolo11/config/yolo11x-obb_mtl[20,22].yaml",
        expected_source="exact",
        expected_name_exact="MTL[T=17]-YOLO11x-DOTAv1",
    ),
    RowSpec(
        key="dmtl_t24",
        display_label="D-MTL T=24",
        method="mtl",
        model_config="src/yolo11/config/yolo11x-obb_mtl[17,19,20,22].yaml",
        expected_source="exact",
        expected_name_exact="MTL[T=24]-YOLO11x-DOTAv1",
    ),
    RowSpec(
        key="dmtl_t60",
        display_label="D-MTL T=60",
        method="mtl",
        model_config="src/yolo11/config/yolo11x-obb_mtl[8,9,10,13,16,17,19,20,22].yaml",
        expected_source="exact",
        expected_name_exact="MTL[T=60]-YOLO11x-DOTAv1",
    ),
    RowSpec(
        key="rkmtl_tau_0p81",
        display_label="Rk-MTL tau=0.81",
        method="rkmtl",
        model_config="src/yolo11/config/yolo11x-obb.yaml",
        expected_source="rounded",
        expected_name_prefix="Rk-MTL[tau=0.81,",
        tau=0.81,
    ),
)


def _load_expected_param_rows(csv_path: Path) -> Dict[str, int]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "Name" not in reader.fieldnames or "model/parameters" not in reader.fieldnames:
            raise ValueError(f"{csv_path} must contain 'Name' and 'model/parameters' columns.")
        out: Dict[str, int] = {}
        for row in reader:
            name = str(row["Name"]).strip()
            params = int(str(row["model/parameters"]).strip())
            out[name] = params
    if not out:
        raise ValueError(f"No parameter rows found in {csv_path}")
    return out


def _resolve_expected_params(
    spec: RowSpec,
    exact_rows: Dict[str, int],
    rounded_rows: Dict[str, int],
) -> Tuple[str, int]:
    expected_rows = exact_rows if spec.expected_source == "exact" else rounded_rows
    if spec.expected_name_exact is not None:
        if spec.expected_name_exact not in expected_rows:
            raise KeyError(f"Missing exact expected row '{spec.expected_name_exact}'.")
        return spec.expected_name_exact, expected_rows[spec.expected_name_exact]

    if spec.expected_name_prefix is not None:
        matches = [(name, value) for name, value in expected_rows.items() if name.startswith(spec.expected_name_prefix)]
        if len(matches) != 1:
            raise KeyError(
                f"Expected exactly one row with prefix '{spec.expected_name_prefix}', found {len(matches)}."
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


def _build_row_args(spec: RowSpec, args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        model_config=spec.model_config,
        method=spec.method,
        data="src/yolo11/data/dotav1.yaml",
        weights=args.weights,
        selection_checkpoint=args.selection_checkpoint if spec.method == "rkmtl" else None,
        T=None,
        tau=spec.tau,
        epochs=1,
        imgsz=args.image_size,
        batch=args.batch_size,
        rank=None,
        lr=0.001,
        export=False,
        project="benchmark",
        exp_name=spec.key,
        save_dir="output",
        device="cpu",
        iou=0.2,
        conf=0.25,
        nms=False,
        aug=False,
        multi_scale=False,
    )


def _infer_yolo_scale_from_config_name(model_config: str) -> Optional[str]:
    match = re.search(r"yolo\d+([nslmx])", Path(model_config).name.lower())
    if match:
        return match.group(1)
    return None


def _instantiate_yolo_from_yaml(model_config: str, num_classes: int) -> object:
    from ultralytics import YOLO

    config_path = Path(model_config).expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Failed to parse YOLO config as a mapping: {config_path}")
    config["nc"] = int(num_classes)
    inferred_scale = _infer_yolo_scale_from_config_name(str(config_path))
    if inferred_scale is not None and "scale" not in config:
        config["scale"] = inferred_scale

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_path = Path(tmpdir) / config_path.name
        temp_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        model = YOLO(str(temp_path), task="detect")
    return model


def _build_model_for_row(spec: RowSpec, args: argparse.Namespace) -> Tuple[object, List[str], str]:
    if spec.method == "mtl":
        model = _instantiate_yolo_from_yaml(spec.model_config, num_classes=int(args.num_classes))
        load_weights_into_model(model, args.weights)
        return model, [], "model_config_nc_override"

    row_args = _build_row_args(spec, args)
    model, replaced = build_training_model(row_args, spec.method)
    source_kind = "selection_checkpoint" if spec.method == "rkmtl" else "model_config"
    return model, list(replaced), source_kind


def _render_tex_table(rows: List[Dict[str, object]], image_size: int) -> str:
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Config & Params (M) & $\Delta$Params & GMACs & $\Delta$MACs & Latency (ms) & $\Delta$Latency \\",
        r"\midrule",
        rf"\multicolumn{{7}}{{l}}{{\textit{{Exp. 2 -- YOLO11x / DOTA-v1 ({image_size}x{image_size})}}}} \\",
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
            "Benchmark Exp. 2 (YOLO11x / DOTA-v1) and export a paper-style cost table. "
            "The script measures exact parameter counts, GMACs, and forward latency for "
            "the baseline, D-MTL T={17,24,60}, and Rk-MTL tau=0.81."
        )
    )
    parser.add_argument("--image_size", type=int, default=640)
    parser.add_argument("--num_classes", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--warmup_iters", type=int, default=200)
    parser.add_argument("--repeat_loops", type=int, default=60)
    parser.add_argument("--inner_iters", type=int, default=50)
    parser.add_argument("--cpu_threads", type=int, default=None)
    parser.add_argument("--cudnn_benchmark", action="store_true")
    parser.add_argument(
        "--weights",
        type=str,
        default=DEFAULT_WEIGHTS,
        help=(
            "Initialization checkpoint used to populate compatible weights before measuring. "
            "Defaults to the trained DOTA baseline checkpoint so the 15-class detection head matches."
        ),
    )
    parser.add_argument("--selection_checkpoint", type=str, default=DEFAULT_SELECTION_CHECKPOINT)
    parser.add_argument("--exact_params_csv", type=str, default=DEFAULT_EXACT_PARAMS_CSV)
    parser.add_argument("--rounded_params_csv", type=str, default=DEFAULT_ROUNDED_PARAMS_CSV)
    parser.add_argument("--output_csv", type=str, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--output_json", type=str, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--output_tex", type=str, default=DEFAULT_RESULTS_TEX)
    parser.add_argument(
        "--strict_params",
        action="store_true",
        default=False,
        help=(
            "Fail if the measured parameter count disagrees materially with the reference CSV rows. "
            "By default the reference rows are treated as soft checks because the Rk-MTL row is only available rounded."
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

    register_custom_ultralytics_modules()

    exact_params_csv = Path(args.exact_params_csv).expanduser().resolve()
    rounded_params_csv = Path(args.rounded_params_csv).expanduser().resolve()
    exact_rows = _load_expected_param_rows(exact_params_csv)
    rounded_rows = _load_expected_param_rows(rounded_params_csv)

    selection_checkpoint = Path(args.selection_checkpoint).expanduser().resolve()
    if not selection_checkpoint.exists():
        raise FileNotFoundError(f"Missing selection checkpoint: {selection_checkpoint}")

    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing initialization weights: {weights_path}")

    results: List[Dict[str, object]] = []
    baseline_params: Optional[int] = None
    baseline_macs: Optional[int] = None
    baseline_latency_ms: Optional[float] = None

    for spec in ROW_SPECS:
        print(f"Benchmarking {spec.display_label}...", flush=True)
        model, replaces, source_kind = _build_model_for_row(spec=spec, args=args)

        params_pre_materialization, trainable_params_pre_materialization = count_parameters(model.model)
        initialize_lazy_mtl_parameters(model, imgsz=int(args.image_size))
        total_params, trainable_params = count_parameters(model.model)
        macs = int(
            round(
                calculate_model_multiplications(
                    model.model,
                    input_shape=(1, 3, int(args.image_size), int(args.image_size)),
                )
            )
        )
        latency = _measure_latency_ms(
            model=model.model,
            device=device,
            batch_size=int(args.batch_size),
            image_size=int(args.image_size),
            warmup_iters=int(args.warmup_iters),
            repeat_loops=int(args.repeat_loops),
            inner_iters=int(args.inner_iters),
        )

        expected_name, expected_params = _resolve_expected_params(
            spec=spec,
            exact_rows=exact_rows,
            rounded_rows=rounded_rows,
        )
        reference_status, reference_gap = _classify_reference_match(
            params_pre_materialization=params_pre_materialization,
            params_post_materialization=total_params,
            reference_params=expected_params,
        )
        if reference_status == "mismatch":
            message = (
                f"{spec.display_label}: post-materialization params {total_params:,} do not align with "
                f"reference {expected_params:,} ({expected_name})."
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
                "macs": macs,
                "gmacs": macs / 1e9,
                "gmacs_display": _format_gmacs(macs),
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
        print(
            f"Finished {spec.display_label}: "
            f"Params={results[-1]['params_m_display']}M, "
            f"GMACs={results[-1]['gmacs_display']}, "
            f"Latency={results[-1]['latency_mean_ms']:.4f} ms",
            flush=True,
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
            writer.writerow({**row, "resolved_replaces": json.dumps(row["resolved_replaces"])})

    metadata = {
        "script": "benchmark_yolo11x_dotav1_exp2.py",
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "weights": str(weights_path),
        "selection_checkpoint": str(selection_checkpoint),
        "exact_params_csv": str(exact_params_csv),
        "rounded_params_csv": str(rounded_params_csv),
        "gmacs_definition": "GMACs are theoretical forward-pass multiplication counts per sample, reported in billions.",
        "latency_definition": "Latency is the measured mean forward-pass inference time per batch in milliseconds.",
        "results": results,
    }
    json_output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tex_output.write_text(_render_tex_table(results, image_size=int(args.image_size)), encoding="utf-8")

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
            f"DeltaLatency={row['delta_latency_display']}"
        )


if __name__ == "__main__":
    main()
