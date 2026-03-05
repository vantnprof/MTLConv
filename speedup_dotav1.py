import argparse
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Tuple, Union

import torch
import yaml
from tqdm.auto import tqdm

from evaluation_dotav1 import (
    count_parameters,
    detect_method_from_text,
    infer_rank_from_state_dict,
    load_model_with_fallback,
    parse_rank_from_name,
    patch_missing_rank_attributes,
    register_custom_ultralytics_modules,
    temporary_rank_argv,
)
from utils.computation import calculate_model_multiplications


IMAGE_EXTS = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm"}

DEFAULT_TABLE_VANILLA_CONFIG = "src/yolo11/config/yolo11x-obb.yaml"
DEFAULT_TABLE_LOWRANK_CONFIG = "src/yolo11/config/yolo11x-obb_lowrank.yaml"
DEFAULT_TABLE_MLCONV_CONFIG = "src/yolo11/config/yolo11x-obb_mlconv.yaml"

DEFAULT_MTL_T17_CONFIG = "src/yolo11/config/yolo11x-obb_mtl[20,22].yaml"
DEFAULT_MTL_T24_CONFIG = "src/yolo11/config/yolo11x-obb_mtl[17,19,20,22].yaml"
DEFAULT_MTL_T60_CONFIG = "src/yolo11/config/yolo11x-obb_mtl[8,9,10,13,16,17,19,20,22].yaml"
DEFAULT_MTL_T61_CONFIG = "src/yolo11/config/yolo11x-obb_mtl[7,8,9,10,13,16,17,19,20,22].yaml"


@dataclass
class TableSpec:
    group_label: str
    method_label: str
    config_label: str
    method: str
    rank: Optional[int]
    checkpoint: Optional[str]
    model_config: Optional[str]


def resolve_device(device: str) -> str:
    if device.lower() == "gpu":
        return "cuda"
    return device


def resolve_required_path(path_str: str, arg_name: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{arg_name} not found: {path}")
    return path


def resolve_optional_path(path_str: Optional[str], arg_name: str) -> Optional[Path]:
    if not path_str:
        return None
    return resolve_required_path(path_str, arg_name)


def _first_existing_path(candidates: List[str]) -> Optional[Path]:
    for candidate in candidates:
        path = Path(candidate).expanduser().resolve()
        if path.exists():
            return path
    return None


def _resolve_table_checkpoint(
    explicit_path: Optional[str],
    auto_candidates: List[str],
    row_label: str,
    enabled: bool,
    required: bool,
) -> Optional[str]:
    if not enabled:
        return None
    if explicit_path:
        return str(resolve_required_path(explicit_path, f"{row_label} checkpoint"))

    auto_path = _first_existing_path(auto_candidates)
    if auto_path is not None:
        print(f"[table] {row_label}: using checkpoint {auto_path}")
        return str(auto_path)

    if required:
        raise FileNotFoundError(
            f"[table] {row_label}: checkpoint not found. "
            "Pass the row-specific --table_ckpt_* argument or use --no_checkpoints/--allow_arch_fallback."
        )
    print(f"[table] {row_label}: no checkpoint found, using config-only build.")
    return None


def load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML format: expected mapping at {path}")
    return data


def _count_images_in_path(path: Path) -> int:
    if path.is_dir():
        return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if path.is_file():
        if path.suffix.lower() == ".txt":
            with path.open("r", encoding="utf-8") as f:
                return sum(1 for line in f if line.strip())
        return 1 if path.suffix.lower() in IMAGE_EXTS else 0
    return 0


def _resolve_data_source(entry: Union[str, List[str]], data_root: Path, yaml_dir: Path) -> int:
    if isinstance(entry, list):
        return sum(_resolve_data_source(item, data_root, yaml_dir) for item in entry)
    if not isinstance(entry, str) or not entry.strip():
        return 0

    source = Path(entry)
    candidates: List[Path] = []
    if source.is_absolute():
        candidates.append(source)
    else:
        candidates.append((data_root / source).resolve())
        candidates.append((yaml_dir / source).resolve())
        candidates.append((Path.cwd() / source).resolve())

    for candidate in candidates:
        if candidate.exists():
            return _count_images_in_path(candidate)
    return 0


def count_split_samples(data_yaml: Path, split: str) -> int:
    cfg = load_yaml(data_yaml)
    split_entry = cfg.get(split)
    if split_entry is None:
        raise ValueError(f"Split '{split}' not found in data YAML: {data_yaml}")

    data_root_raw = cfg.get("path", "")
    data_root = Path(data_root_raw) if isinstance(data_root_raw, str) and data_root_raw.strip() else data_yaml.parent
    if not data_root.is_absolute():
        data_root = (data_yaml.parent / data_root).resolve()
    else:
        data_root = data_root.resolve()

    yaml_dir = data_yaml.parent.resolve()
    return _resolve_data_source(split_entry, data_root=data_root, yaml_dir=yaml_dir)


def _resolve_dataset_root(cfg: Dict[str, object], data_yaml: Path) -> Path:
    data_root_raw = cfg.get("path", "")
    data_root = Path(data_root_raw) if isinstance(data_root_raw, str) and data_root_raw.strip() else data_yaml.parent
    if not data_root.is_absolute():
        data_root = (data_yaml.parent / data_root).resolve()
    else:
        data_root = data_root.resolve()
    return data_root


def _resolve_existing_source_path(
    source: Path,
    data_root: Path,
    yaml_dir: Path,
    txt_dir: Optional[Path] = None,
) -> Optional[Path]:
    candidates: List[Path] = []
    if source.is_absolute():
        candidates.append(source.resolve())
    else:
        if txt_dir is not None:
            candidates.append((txt_dir / source).resolve())
        candidates.append((data_root / source).resolve())
        candidates.append((yaml_dir / source).resolve())
        candidates.append((Path.cwd() / source).resolve())

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _collect_images_from_source(
    entry: Union[str, List[str]],
    data_root: Path,
    yaml_dir: Path,
    txt_dir: Optional[Path] = None,
) -> List[Path]:
    if isinstance(entry, list):
        paths: List[Path] = []
        for item in entry:
            paths.extend(_collect_images_from_source(item, data_root=data_root, yaml_dir=yaml_dir, txt_dir=txt_dir))
        return paths

    if not isinstance(entry, str) or not entry.strip():
        return []

    source = Path(entry.strip())
    resolved = _resolve_existing_source_path(source, data_root=data_root, yaml_dir=yaml_dir, txt_dir=txt_dir)
    if resolved is None:
        return []

    if resolved.is_dir():
        return sorted(
            p.resolve()
            for p in resolved.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )

    if resolved.is_file() and resolved.suffix.lower() == ".txt":
        paths: List[Path] = []
        with resolved.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                paths.extend(
                    _collect_images_from_source(
                        line,
                        data_root=data_root,
                        yaml_dir=yaml_dir,
                        txt_dir=resolved.parent,
                    )
                )
        return paths

    if resolved.is_file() and resolved.suffix.lower() in IMAGE_EXTS:
        return [resolved.resolve()]

    return []


def _resolve_split_image_paths(data_yaml: Path, split: str) -> List[Path]:
    cfg = load_yaml(data_yaml)
    split_entry = cfg.get(split)
    if split_entry is None:
        raise ValueError(f"Split '{split}' not found in data YAML: {data_yaml}")

    data_root = _resolve_dataset_root(cfg, data_yaml)
    yaml_dir = data_yaml.parent.resolve()
    paths = _collect_images_from_source(split_entry, data_root=data_root, yaml_dir=yaml_dir)

    deduped = list(OrderedDict((str(p), p) for p in paths).values())
    return deduped


def prepare_subset_data_yaml(
    data_yaml: Path,
    split: str,
    max_samples: Optional[int],
) -> Tuple[Path, Optional[TemporaryDirectory], int, int]:
    full_paths = _resolve_split_image_paths(data_yaml, split)
    total_samples = len(full_paths)
    if total_samples <= 0:
        raise RuntimeError(
            f"Could not infer a positive number of images for split '{split}' from data YAML: {data_yaml}"
        )

    if max_samples is None:
        return data_yaml, None, total_samples, total_samples

    if max_samples <= 0:
        raise ValueError("--max_samples must be > 0 when provided.")

    used_samples = min(max_samples, total_samples)
    if used_samples == total_samples:
        return data_yaml, None, total_samples, total_samples

    subset_ctx = TemporaryDirectory(prefix="speedup_dotav1_subset_")
    subset_dir = Path(subset_ctx.name).resolve()
    subset_txt = subset_dir / f"{split}_subset_{used_samples}.txt"
    subset_yaml = subset_dir / f"{data_yaml.stem}_{split}_subset_{used_samples}.yaml"

    subset_txt.write_text("\n".join(str(p) for p in full_paths[:used_samples]) + "\n", encoding="utf-8")

    cfg = load_yaml(data_yaml)
    cfg[split] = str(subset_txt)
    with subset_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    return subset_yaml, subset_ctx, total_samples, used_samples


def extract_model_rank(
    model: "YOLO",  # type: ignore[name-defined]
    method: str,
    checkpoint_name: str,
    rank_arg: Optional[int],
) -> Optional[int]:
    rank = rank_arg if rank_arg is not None else parse_rank_from_name(checkpoint_name, method)
    if rank is None and method in ("lowrank", "mlconv"):
        state_dict = OrderedDict(model.model.state_dict())
        rank = infer_rank_from_state_dict(state_dict, method)
    return patch_missing_rank_attributes(model.model, method=method, rank_hint=rank)


def load_model_for_speed(
    checkpoint_path: Path,
    method: str,
    model_config: Optional[str],
    rank_hint: Optional[int],
) -> Tuple["YOLO", str, Optional[int], Optional[Path], str]:  # type: ignore[name-defined]
    requested_method = method
    if requested_method == "auto":
        method_from_name = detect_method_from_text(checkpoint_path.name)
        if method_from_name in ("vanilla", "lowrank", "mlconv", "mtl"):
            requested_method = method_from_name

    model, resolved_method, resolved_config, load_mode = load_model_with_fallback(
        checkpoint_path=checkpoint_path,
        method=requested_method,
        model_config=model_config,
        rank_hint=rank_hint,
    )
    resolved_rank = extract_model_rank(model, resolved_method, checkpoint_path.name, rank_hint)
    return model, resolved_method, resolved_rank, resolved_config, load_mode


def load_model_from_config(
    method: str,
    model_config: str,
    rank_hint: Optional[int],
) -> Tuple["YOLO", str, Optional[int], Path, str]:  # type: ignore[name-defined]
    if method == "auto":
        raise ValueError("Method 'auto' is not supported for config-only model loading.")
    cfg_path = resolve_required_path(model_config, "--model_config")

    from ultralytics import YOLO

    with temporary_rank_argv(rank_hint, enabled=method in ("lowrank", "mlconv")):
        model = YOLO(str(cfg_path), task="detect")

    resolved_rank = patch_missing_rank_attributes(model.model, method=method, rank_hint=rank_hint)
    if resolved_rank is None and method in ("lowrank", "mlconv"):
        inferred = infer_rank_from_state_dict(OrderedDict(model.model.state_dict()), method)
        resolved_rank = patch_missing_rank_attributes(model.model, method=method, rank_hint=inferred)
    return model, method, resolved_rank, cfg_path, "config_only"


def load_entry_model(
    label: str,
    checkpoint_path: Optional[Path],
    method: str,
    model_config: Optional[str],
    rank_hint: Optional[int],
    allow_config_only: bool,
) -> Tuple["YOLO", str, Optional[int], Optional[Path], str]:  # type: ignore[name-defined]
    if checkpoint_path is not None:
        return load_model_for_speed(
            checkpoint_path=checkpoint_path,
            method=method,
            model_config=model_config,
            rank_hint=rank_hint,
        )

    if not allow_config_only:
        raise ValueError(
            f"{label}: checkpoint is required for strict apple-to-apple comparison. "
            "Use --allow_arch_fallback or --no_checkpoints to enable config-only builds."
        )
    if not model_config:
        raise ValueError(f"{label}: --model_config is required when checkpoint is omitted.")

    model, resolved_method, resolved_rank, resolved_cfg, load_mode = load_model_from_config(
        method=method,
        model_config=model_config,
        rank_hint=rank_hint,
    )
    return model, resolved_method, resolved_rank, resolved_cfg, load_mode


def run_validation_speed(
    model: "YOLO",  # type: ignore[name-defined]
    repeats: int,
    data: str,
    split: str,
    imgsz: int,
    batch: int,
    workers: int,
    device: str,
    conf: float,
    iou: float,
    nms: bool,
    half: bool,
    project: Optional[str],
    name_prefix: Optional[str],
    run_label: str,
    show_progress: bool,
) -> Dict[str, float]:
    if repeats <= 0:
        raise ValueError("--repeats must be > 0")

    inference_ms_list: List[float] = []
    preprocess_ms_list: List[float] = []
    postprocess_ms_list: List[float] = []

    iterator = tqdm(
        range(repeats),
        total=repeats,
        desc=f"{run_label} val",
        unit="rep",
        leave=False,
        disable=not show_progress,
    )
    for rep in iterator:
        val_kwargs = {
            "data": data,
            "split": split,
            "imgsz": imgsz,
            "batch": batch,
            "workers": workers,
            "device": device,
            "conf": conf,
            "iou": iou,
            "nms": nms,
            "half": half,
            "plots": False,
            "save_json": False,
            "verbose": False,
        }
        if project:
            val_kwargs["project"] = project
        if name_prefix:
            val_kwargs["name"] = f"{name_prefix}_{run_label}_r{rep + 1}"

        metrics_obj = model.val(**val_kwargs)
        speed = getattr(metrics_obj, "speed", None)
        if not isinstance(speed, dict):
            raise RuntimeError("Ultralytics validator did not return speed metrics.")

        inference_ms = speed.get("inference")
        if inference_ms is None:
            raise RuntimeError("Missing `inference` speed metric from validation output.")

        inference_ms_list.append(float(inference_ms))
        preprocess_ms_list.append(float(speed.get("preprocess", 0.0)))
        postprocess_ms_list.append(float(speed.get("postprocess", 0.0)))

    return {
        "inference_ms_mean": float(mean(inference_ms_list)),
        "inference_ms_std": float(stdev(inference_ms_list)) if len(inference_ms_list) > 1 else 0.0,
        "preprocess_ms_mean": float(mean(preprocess_ms_list)),
        "postprocess_ms_mean": float(mean(postprocess_ms_list)),
    }


def benchmark_model(
    model: "YOLO",  # type: ignore[name-defined]
    repeats: int,
    data: str,
    split: str,
    imgsz: int,
    batch: int,
    workers: int,
    device: str,
    conf: float,
    iou: float,
    nms: bool,
    half: bool,
    project: Optional[str],
    name_prefix: Optional[str],
    run_label: str,
    show_progress: bool,
) -> Dict[str, object]:
    input_shape = (1, 3, imgsz, imgsz)
    multiplications = int(calculate_model_multiplications(model.model, input_shape=input_shape))
    total_params, trainable_params = count_parameters(model.model)
    speed = run_validation_speed(
        model=model,
        repeats=repeats,
        data=data,
        split=split,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        conf=conf,
        iou=iou,
        nms=nms,
        half=half,
        project=project,
        name_prefix=name_prefix,
        run_label=run_label,
        show_progress=show_progress,
    )
    return {
        "multiplications": multiplications,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "speed": speed,
    }


def _compute_speedups(
    vanilla_mults: int,
    method_mults: int,
    vanilla_per_sample_s: float,
    method_per_sample_s: float,
) -> Dict[str, float]:
    return {
        "theory_speedup": float("inf") if method_mults == 0 else vanilla_mults / method_mults,
        "impl_speedup": float("inf") if method_per_sample_s == 0 else vanilla_per_sample_s / method_per_sample_s,
    }


def _table_variant_candidates(stem: str, variant: str) -> List[str]:
    if variant == "23":
        return [f"checkpoints/dotav1/{stem}-23.pt", f"checkpoints/dotav1/{stem}.pt"]
    return [f"checkpoints/dotav1/{stem}.pt", f"checkpoints/dotav1/{stem}-23.pt"]


def build_dotav1_table_specs(args: argparse.Namespace) -> List[TableSpec]:
    use_checkpoints = not args.no_checkpoints
    strict_ckpt = use_checkpoints and (not args.allow_arch_fallback)
    variant = args.table_variant

    return [
        TableSpec(
            group_label=r"Group 1($\approx$35M Parameters)",
            method_label="MTL (Ours)",
            config_label="T=61",
            method="mtl",
            rank=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mtl_t61,
                _table_variant_candidates("best_MTL[T=61]-YOLO11x-DOTAv1", variant),
                "MTL T=61",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mtl_t61,
        ),
        TableSpec(
            group_label=r"Group 1($\approx$35M Parameters)",
            method_label="MLconv",
            config_label="R=1",
            method="mlconv",
            rank=1,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mlconv_r1,
                _table_variant_candidates("best_MLconv[R=1]-YOLO11x-DOTAv1", variant),
                "MLconv R=1",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mlconv,
        ),
        TableSpec(
            group_label=r"Group 1($\approx$35M Parameters)",
            method_label="LR",
            config_label="K=180",
            method="lowrank",
            rank=180,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_lr_k180,
                _table_variant_candidates("best_LR[K=180]-YOLO11x-DOTAv1", variant),
                "LR K=180",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_lowrank,
        ),
        TableSpec(
            group_label=r"Group 2($\approx$40M Parameters)",
            method_label="MTL (Ours)",
            config_label="T=60",
            method="mtl",
            rank=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mtl_t60,
                _table_variant_candidates("best_MTL[T=60]-YOLO11x-DOTAv1", variant),
                "MTL T=60",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mtl_t60,
        ),
        TableSpec(
            group_label=r"Group 2($\approx$40M Parameters)",
            method_label="MLconv",
            config_label="R=2",
            method="mlconv",
            rank=2,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mlconv_r2,
                _table_variant_candidates("best_MLconv[R=2]-YOLO11x-DOTAv1", variant),
                "MLconv R=2",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mlconv,
        ),
        TableSpec(
            group_label=r"Group 2($\approx$40M Parameters)",
            method_label="LR",
            config_label="K=220",
            method="lowrank",
            rank=220,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_lr_k220,
                _table_variant_candidates("best_LR[K=220]-YOLO11x-DOTAv1", variant),
                "LR K=220",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_lowrank,
        ),
        TableSpec(
            group_label=r"Group 3($\approx$45M Parameters)",
            method_label="MTL (Ours)",
            config_label="T=24",
            method="mtl",
            rank=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mtl_t24,
                _table_variant_candidates("best_MTL[T=24]-YOLO11x-DOTAv1", variant),
                "MTL T=24",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mtl_t24,
        ),
        TableSpec(
            group_label=r"Group 3($\approx$45M Parameters)",
            method_label="MLconv",
            config_label="R=4",
            method="mlconv",
            rank=4,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mlconv_r4,
                _table_variant_candidates("best_MLconv[R=4]-YOLO11x-DOTAv1", variant),
                "MLconv R=4",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mlconv,
        ),
        TableSpec(
            group_label=r"Group 3($\approx$45M Parameters)",
            method_label="LR",
            config_label="K=265",
            method="lowrank",
            rank=265,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_lr_k265,
                _table_variant_candidates("best_LR[K=265]-YOLO11x-DOTAv1", variant),
                "LR K=265",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_lowrank,
        ),
        TableSpec(
            group_label=r"Group 4($\approx$50M Parameters)",
            method_label="MTL (Ours)",
            config_label="T=17",
            method="mtl",
            rank=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mtl_t17,
                _table_variant_candidates("best_MTL[T=17]-YOLO11x-DOTAv1", variant),
                "MTL T=17",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mtl_t17,
        ),
        TableSpec(
            group_label=r"Group 4($\approx$50M Parameters)",
            method_label="MLconv",
            config_label="R=5",
            method="mlconv",
            rank=5,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mlconv_r5,
                _table_variant_candidates("best_MLconv[R=5]-YOLO11x-DOTAv1", variant),
                "MLconv R=5",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_mlconv,
        ),
        TableSpec(
            group_label=r"Group 4($\approx$50M Parameters)",
            method_label="LR",
            config_label="K=300",
            method="lowrank",
            rank=300,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_lr_k300,
                _table_variant_candidates("best_LR[K=300]-YOLO11x-DOTAv1", variant),
                "LR K=300",
                enabled=use_checkpoints,
                required=strict_ckpt,
            ),
            model_config=args.table_cfg_lowrank,
        ),
    ]


def render_latex_rows(rows: List[Dict[str, object]], decimals: int) -> str:
    lines: List[str] = []
    current_group: Optional[str] = None
    for row in rows:
        group = str(row["group_label"])
        if group != current_group:
            if current_group is not None:
                lines.append(r"\addlinespace")
                lines.append(r"\hline")
            lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{group}}}}} \\")
            lines.append(r"\addlinespace")
            current_group = group
        lines.append(
            f"{row['method_label']} & {row['config_label']} & "
            f"{float(row['theory_speedup']):.{decimals}f}$\\times$ & "
            f"{float(row['impl_speedup']):.{decimals}f}$\\times$ \\\\"
        )
    return "\n".join(lines)


def run_single_mode(args: argparse.Namespace, device: str, data_yaml: Path) -> None:
    allow_config_only = args.no_checkpoints or args.allow_arch_fallback

    vanilla_checkpoint = None if args.no_checkpoints else resolve_required_path(args.vanilla_checkpoint, "--vanilla_checkpoint")
    method_checkpoint = None if args.no_checkpoints else resolve_optional_path(args.method_checkpoint, "--method_checkpoint")

    if not args.no_checkpoints and method_checkpoint is None:
        raise ValueError("--method_checkpoint is required in --mode single unless --no_checkpoints is used.")

    vanilla_model, vanilla_method, vanilla_rank, vanilla_config, vanilla_load_mode = load_entry_model(
        label="Vanilla",
        checkpoint_path=vanilla_checkpoint,
        method="vanilla",
        model_config=args.vanilla_model_config or args.table_cfg_vanilla,
        rank_hint=None,
        allow_config_only=allow_config_only,
    )

    method_model, method_resolved, method_rank, method_config, method_load_mode = load_entry_model(
        label="Method",
        checkpoint_path=method_checkpoint,
        method=args.method,
        model_config=args.method_model_config,
        rank_hint=args.rank,
        allow_config_only=allow_config_only,
    )

    benchmark_data_yaml, subset_ctx, source_sample_count, timed_sample_count = prepare_subset_data_yaml(
        data_yaml=data_yaml,
        split=args.split,
        max_samples=args.max_samples,
    )

    try:
        print("Timing vanilla model...")
        vanilla_stats = benchmark_model(
            model=vanilla_model,
            repeats=args.repeats,
            data=str(benchmark_data_yaml),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            conf=args.conf,
            iou=args.iou,
            nms=args.nms,
            half=args.half,
            project=args.project,
            name_prefix=args.name,
            run_label="vanilla",
            show_progress=not args.disable_tqdm,
        )

        print("Timing method model...")
        method_stats = benchmark_model(
            model=method_model,
            repeats=args.repeats,
            data=str(benchmark_data_yaml),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            conf=args.conf,
            iou=args.iou,
            nms=args.nms,
            half=args.half,
            project=args.project,
            name_prefix=args.name,
            run_label="method",
            show_progress=not args.disable_tqdm,
        )

        vanilla_per_sample_s = float(vanilla_stats["speed"]["inference_ms_mean"]) / 1000.0
        method_per_sample_s = float(method_stats["speed"]["inference_ms_mean"]) / 1000.0
        speedup = _compute_speedups(
            vanilla_mults=int(vanilla_stats["multiplications"]),
            method_mults=int(method_stats["multiplications"]),
            vanilla_per_sample_s=vanilla_per_sample_s,
            method_per_sample_s=method_per_sample_s,
        )

        print("\n=== Setup ===")
        print("Backbone: YOLO11 (OBB)")
        print(f"Dataset: DOTAv1 {args.split} | Timed samples: {timed_sample_count:,}")
        if timed_sample_count != source_sample_count:
            print(f"Subset: first {timed_sample_count:,} / {source_sample_count:,} samples (--max_samples={args.max_samples})")
        print(f"Data YAML: {benchmark_data_yaml}")
        print(f"Device: {device} | Batch size: {args.batch} | Repeats: {args.repeats}")
        print(f"Image size: {args.imgsz} | Half: {args.half} | NMS: {args.nms}")

        print("\n=== Vanilla ===")
        print(f"Resolved method: {vanilla_method}")
        if vanilla_rank is not None:
            print(f"Resolved rank: {vanilla_rank}")
        print(f"Load mode: {vanilla_load_mode}")
        if vanilla_config is not None:
            print(f"Resolved config: {vanilla_config}")
        print(
            f"Parameters: total={int(vanilla_stats['total_params']):,} | "
            f"trainable={int(vanilla_stats['trainable_params']):,}"
        )
        print(f"Theoretical multiplications per sample: {int(vanilla_stats['multiplications']):,}")
        print(
            f"Inference speed: {float(vanilla_stats['speed']['inference_ms_mean']):.6f} ms/image "
            f"(std {float(vanilla_stats['speed']['inference_ms_std']):.6f})"
        )

        print("\n=== Method ===")
        print(f"Resolved method: {method_resolved}")
        if method_rank is not None:
            print(f"Resolved rank: {method_rank}")
        print(f"Load mode: {method_load_mode}")
        if method_config is not None:
            print(f"Resolved config: {method_config}")
        print(
            f"Parameters: total={int(method_stats['total_params']):,} | "
            f"trainable={int(method_stats['trainable_params']):,}"
        )
        print(f"Theoretical multiplications per sample: {int(method_stats['multiplications']):,}")
        print(
            f"Inference speed: {float(method_stats['speed']['inference_ms_mean']):.6f} ms/image "
            f"(std {float(method_stats['speed']['inference_ms_std']):.6f})"
        )

        print("\n=== Speed-up ===")
        print(f"Speed-up (vanilla / method): {speedup['impl_speedup']:.6f}x")
        print(f"Theoretical speed-up (vanilla / method): {speedup['theory_speedup']:.6f}x")
    finally:
        if subset_ctx is not None:
            subset_ctx.cleanup()


def run_table_mode(args: argparse.Namespace, device: str, data_yaml: Path) -> None:
    use_checkpoints = not args.no_checkpoints
    strict_ckpt = use_checkpoints and (not args.allow_arch_fallback)

    if args.no_checkpoints:
        print("[table] --no_checkpoints enabled: using config-only models for all rows.")
    elif args.allow_arch_fallback:
        print("[table] --allow_arch_fallback enabled: missing/unloadable checkpoints will use config-only fallback.")

    baseline_ckpt_str = _resolve_table_checkpoint(
        explicit_path=args.table_ckpt_baseline if args.table_ckpt_baseline else args.vanilla_checkpoint,
        auto_candidates=_table_variant_candidates("best_YOLO11x-DOTAv1", args.table_variant),
        row_label="Baseline",
        enabled=use_checkpoints,
        required=strict_ckpt,
    )
    baseline_ckpt = Path(baseline_ckpt_str).resolve() if baseline_ckpt_str else None

    specs = build_dotav1_table_specs(args)
    benchmark_data_yaml, subset_ctx, source_sample_count, timed_sample_count = prepare_subset_data_yaml(
        data_yaml=data_yaml,
        split=args.split,
        max_samples=args.max_samples,
    )

    try:
        print("Loading baseline model...")
        vanilla_model, vanilla_method, vanilla_rank, vanilla_config, vanilla_load_mode = load_entry_model(
            label="Baseline",
            checkpoint_path=baseline_ckpt,
            method="vanilla",
            model_config=args.table_cfg_vanilla,
            rank_hint=None,
            allow_config_only=(args.no_checkpoints or args.allow_arch_fallback),
        )

        print("Timing baseline model...")
        vanilla_stats = benchmark_model(
            model=vanilla_model,
            repeats=args.repeats,
            data=str(benchmark_data_yaml),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            conf=args.conf,
            iou=args.iou,
            nms=args.nms,
            half=args.half,
            project=args.project,
            name_prefix=args.name,
            run_label="vanilla",
            show_progress=not args.disable_tqdm,
        )
        vanilla_per_sample_s = float(vanilla_stats["speed"]["inference_ms_mean"]) / 1000.0

        rows: List[Dict[str, object]] = []
        row_iterator = tqdm(
            specs,
            total=len(specs),
            desc="Table rows",
            unit="row",
            leave=True,
            disable=not args.show_row_progress,
        )
        for spec in row_iterator:
            row_iterator.set_postfix_str(f"{spec.method_label} {spec.config_label}")
            print(f"Loading {spec.method_label} {spec.config_label} ...")
            ckpt_path = Path(spec.checkpoint).resolve() if spec.checkpoint else None
            try:
                method_model, resolved_method, resolved_rank, resolved_config, method_load_mode = load_entry_model(
                    label=f"{spec.method_label} {spec.config_label}",
                    checkpoint_path=ckpt_path,
                    method=spec.method,
                    model_config=spec.model_config,
                    rank_hint=spec.rank,
                    allow_config_only=(args.no_checkpoints or args.allow_arch_fallback),
                )
            except Exception as exc:  # noqa: BLE001
                if (not args.allow_arch_fallback) or ckpt_path is None:
                    raise
                reason = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
                print(
                    f"[table] {spec.method_label} {spec.config_label}: checkpoint load failed "
                    f"({reason}). Retrying config-only."
                )
                method_model, resolved_method, resolved_rank, resolved_config, method_load_mode = load_entry_model(
                    label=f"{spec.method_label} {spec.config_label}",
                    checkpoint_path=None,
                    method=spec.method,
                    model_config=spec.model_config,
                    rank_hint=spec.rank,
                    allow_config_only=True,
                )
                ckpt_path = None

            print(f"Timing {spec.method_label} {spec.config_label} ...")
            method_stats = benchmark_model(
                model=method_model,
                repeats=args.repeats,
                data=str(benchmark_data_yaml),
                split=args.split,
                imgsz=args.imgsz,
                batch=args.batch,
                workers=args.workers,
                device=device,
                conf=args.conf,
                iou=args.iou,
                nms=args.nms,
                half=args.half,
                project=args.project,
                name_prefix=args.name,
                run_label=f"{spec.method.lower()}_{spec.config_label.lower().replace('=', '')}",
                show_progress=not args.disable_tqdm,
            )
            method_per_sample_s = float(method_stats["speed"]["inference_ms_mean"]) / 1000.0
            speedup = _compute_speedups(
                vanilla_mults=int(vanilla_stats["multiplications"]),
                method_mults=int(method_stats["multiplications"]),
                vanilla_per_sample_s=vanilla_per_sample_s,
                method_per_sample_s=method_per_sample_s,
            )

            rows.append(
                {
                    "group_label": spec.group_label,
                    "method_label": spec.method_label,
                    "config_label": spec.config_label,
                    "method": resolved_method,
                    "rank": resolved_rank,
                    "checkpoint": str(ckpt_path) if ckpt_path else None,
                    "model_config": str(resolved_config) if resolved_config else spec.model_config,
                    "load_mode": method_load_mode,
                    "total_params": method_stats["total_params"],
                    "trainable_params": method_stats["trainable_params"],
                    "multiplications": method_stats["multiplications"],
                    "inference_ms_mean": method_stats["speed"]["inference_ms_mean"],
                    "inference_ms_std": method_stats["speed"]["inference_ms_std"],
                    "theory_speedup": speedup["theory_speedup"],
                    "impl_speedup": speedup["impl_speedup"],
                }
            )

        print("\n=== Setup ===")
        print("Backbone: YOLO11 (OBB)")
        print(f"Dataset: DOTAv1 {args.split} | Timed samples: {timed_sample_count:,}")
        if timed_sample_count != source_sample_count:
            print(f"Subset: first {timed_sample_count:,} / {source_sample_count:,} samples (--max_samples={args.max_samples})")
        print(f"Data YAML: {benchmark_data_yaml}")
        print(f"Device: {device} | Batch size: {args.batch} | Repeats: {args.repeats}")
        print(f"Image size: {args.imgsz} | Half: {args.half} | NMS: {args.nms}")
        print(f"Table variant: {args.table_variant}")

        print("\n=== Baseline (Vanilla) ===")
        print(f"Load mode: {vanilla_load_mode}")
        if baseline_ckpt is not None:
            print(f"Checkpoint: {baseline_ckpt}")
        if vanilla_config is not None:
            print(f"Resolved config: {vanilla_config}")
        print(
            f"Parameters: total={int(vanilla_stats['total_params']):,} | "
            f"trainable={int(vanilla_stats['trainable_params']):,}"
        )
        print(f"Theoretical multiplications per sample: {int(vanilla_stats['multiplications']):,}")
        print(
            f"Inference speed: {float(vanilla_stats['speed']['inference_ms_mean']):.6f} ms/image "
            f"(std {float(vanilla_stats['speed']['inference_ms_std']):.6f})"
        )

        print("\n=== Table Values (Normalized to Vanilla) ===")
        for row in rows:
            print(
                f"{row['group_label']} | {row['method_label']} {row['config_label']} | "
                f"Theory={float(row['theory_speedup']):.{args.table_decimals}f}x | "
                f"Implementation={float(row['impl_speedup']):.{args.table_decimals}f}x | "
                f"Params={int(row['total_params']):,} | Load={row['load_mode']}"
            )

        latex_rows = render_latex_rows(rows, decimals=args.table_decimals)
        print("\n=== LaTeX Rows ===")
        print(latex_rows)

        if args.table_output:
            output_path = Path(args.table_output).expanduser().resolve()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(latex_rows + "\n", encoding="utf-8")
            print(f"\nSaved LaTeX rows to: {output_path}")
    finally:
        if subset_ctx is not None:
            subset_ctx.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "DOTAv1 speed comparison utilities. "
            "Use --mode single for one method-vs-baseline, or --mode table "
            "to generate the 4-group CVPR table rows."
        )
    )
    parser.add_argument("--mode", type=str, default="single", choices=["single", "table"], help="Benchmark mode.")

    parser.add_argument(
        "--vanilla_checkpoint",
        type=str,
        default="yolo11x.pt",
        help="Vanilla checkpoint path for single mode or baseline override for table mode.",
    )
    parser.add_argument(
        "--method_checkpoint",
        type=str,
        default=None,
        help="Method checkpoint path for single mode.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=["auto", "vanilla", "lowrank", "mlconv", "mtl"],
        help="Method type for single mode method checkpoint/config.",
    )
    parser.add_argument("--rank", type=int, default=None, help="Optional rank hint for single mode lowrank/mlconv.")
    parser.add_argument("--vanilla_model_config", type=str, default=None, help="Optional baseline model YAML for single mode.")
    parser.add_argument("--method_model_config", type=str, default=None, help="Optional method model YAML for single mode.")

    parser.add_argument("--data", type=str, default="src/yolo11/data/dotav1.yaml", help="DOTAv1 data YAML path.")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="Dataset split.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--batch", type=int, default=1, help="Validation batch size. Keep 1 for paper table.")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader workers.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of repeated validation speed runs.")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optionally limit validation to the first N images from the selected split.",
    )

    parser.add_argument("--conf", type=float, default=0.7, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.2, help="IoU threshold.")
    parser.add_argument("--nms", action="store_true", help="Enable NMS in validation.")
    parser.add_argument("--half", action="store_true", help="Use FP16 validation when supported.")
    parser.add_argument("--project", type=str, default=None, help="Optional Ultralytics project dir for val artifacts.")
    parser.add_argument("--name", type=str, default=None, help="Optional run-name prefix for repeated val runs.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device, e.g. cuda/cpu/gpu.",
    )
    parser.add_argument("--disable_tqdm", action="store_true", help="Disable tqdm progress bars.")

    parser.add_argument("--no_checkpoints", action="store_true", help="Force config-only benchmarking (no checkpoints).")
    parser.add_argument(
        "--allow_arch_fallback",
        action="store_true",
        help="In table mode, fallback to config-only when a checkpoint is missing/unloadable.",
    )
    parser.add_argument(
        "--table_variant",
        type=str,
        default="full",
        choices=["full", "23"],
        help="Checkpoint naming variant for table auto-discovery (full => *DOTAv1.pt, 23 => *DOTAv1-23.pt).",
    )
    parser.add_argument("--table_decimals", type=int, default=3, help="Decimals for table speedup values.")
    parser.add_argument("--table_output", type=str, default=None, help="Optional output path for generated LaTeX rows.")
    parser.add_argument("--show_row_progress", action="store_true", help="Show tqdm progress for table row iteration.")

    parser.add_argument("--table_cfg_vanilla", type=str, default=DEFAULT_TABLE_VANILLA_CONFIG, help="Vanilla model YAML for config-only table baseline.")
    parser.add_argument("--table_cfg_lowrank", type=str, default=DEFAULT_TABLE_LOWRANK_CONFIG, help="Lowrank model YAML for table rows.")
    parser.add_argument("--table_cfg_mlconv", type=str, default=DEFAULT_TABLE_MLCONV_CONFIG, help="MLconv model YAML for table rows.")
    parser.add_argument("--table_cfg_mtl_t17", type=str, default=DEFAULT_MTL_T17_CONFIG, help="MTL config YAML for T=17.")
    parser.add_argument("--table_cfg_mtl_t24", type=str, default=DEFAULT_MTL_T24_CONFIG, help="MTL config YAML for T=24.")
    parser.add_argument("--table_cfg_mtl_t60", type=str, default=DEFAULT_MTL_T60_CONFIG, help="MTL config YAML for T=60.")
    parser.add_argument("--table_cfg_mtl_t61", type=str, default=DEFAULT_MTL_T61_CONFIG, help="MTL config YAML for T=61.")

    parser.add_argument("--table_ckpt_baseline", type=str, default=None, help="Optional table baseline checkpoint override.")
    parser.add_argument("--table_ckpt_mtl_t61", type=str, default=None, help="Optional checkpoint override for MTL T=61.")
    parser.add_argument("--table_ckpt_mlconv_r1", type=str, default=None, help="Optional checkpoint override for MLconv R=1.")
    parser.add_argument("--table_ckpt_lr_k180", type=str, default=None, help="Optional checkpoint override for LR K=180.")
    parser.add_argument("--table_ckpt_mtl_t60", type=str, default=None, help="Optional checkpoint override for MTL T=60.")
    parser.add_argument("--table_ckpt_mlconv_r2", type=str, default=None, help="Optional checkpoint override for MLconv R=2.")
    parser.add_argument("--table_ckpt_lr_k220", type=str, default=None, help="Optional checkpoint override for LR K=220.")
    parser.add_argument("--table_ckpt_mtl_t24", type=str, default=None, help="Optional checkpoint override for MTL T=24.")
    parser.add_argument("--table_ckpt_mlconv_r4", type=str, default=None, help="Optional checkpoint override for MLconv R=4.")
    parser.add_argument("--table_ckpt_lr_k265", type=str, default=None, help="Optional checkpoint override for LR K=265.")
    parser.add_argument("--table_ckpt_mtl_t17", type=str, default=None, help="Optional checkpoint override for MTL T=17.")
    parser.add_argument("--table_ckpt_mlconv_r5", type=str, default=None, help="Optional checkpoint override for MLconv R=5.")
    parser.add_argument("--table_ckpt_lr_k300", type=str, default=None, help="Optional checkpoint override for LR K=300.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data_yaml = resolve_required_path(args.data, "--data")

    register_custom_ultralytics_modules()

    if args.mode == "table":
        run_table_mode(args, device=device, data_yaml=data_yaml)
    else:
        run_single_mode(args, device=device, data_yaml=data_yaml)


if __name__ == "__main__":
    main()
