import argparse
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torchvision import datasets, models, transforms

from evaluation_cifar10 import (
    build_model,
    detect_method_from_state_dict,
    extract_state_dict,
    load_checkpoint_into_model,
    strip_module_prefix,
)
from utils.computation import calculate_model_multiplications


DEFAULT_MTL_T3_REPLACES = ["layer4.1.conv3", "layer4.2"]
DEFAULT_MTL_T15_REPLACES = ["layer3.20.conv3", "layer3.21", "layer3.22", "layer4.0", "layer4.1", "layer4.2"]
DEFAULT_MTL_T42_REPLACES = [
    "layer3.11.conv3",
    "layer3.12",
    "layer3.13",
    "layer3.14",
    "layer3.15",
    "layer3.16",
    "layer3.17",
    "layer3.18",
    "layer3.19",
    "layer3.20",
    "layer3.21",
    "layer3.22",
    "layer4.0",
    "layer4.1",
    "layer4.2",
]


@dataclass
class TableSpec:
    group_label: str
    method_label: str
    config_label: str
    method: str
    rank: Optional[int]
    replaces: Optional[List[str]]
    checkpoint: Optional[str]
    mlconv_format: str = "auto"


def _first_existing_path(candidates: List[str]) -> Optional[Path]:
    for candidate in candidates:
        path = Path(candidate).expanduser().resolve()
        if path.exists():
            return path
    return None


def _resolve_existing_optional_path(path_str: Optional[str], arg_name: str) -> Optional[Path]:
    if not path_str:
        return None
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{arg_name} not found: {path}")
    return path


def _resolve_table_checkpoint(
    explicit_path: Optional[str],
    auto_candidates: List[str],
    row_label: str,
    enabled: bool = True,
) -> Optional[str]:
    if not enabled:
        return None

    if explicit_path:
        path = _resolve_existing_optional_path(explicit_path, f"{row_label} checkpoint")
        assert path is not None
        return str(path)

    auto_path = _first_existing_path(auto_candidates)
    if auto_path is None:
        print(f"[table] {row_label}: no checkpoint found, using architecture-only build.")
        return None

    print(f"[table] {row_label}: using checkpoint {auto_path}")
    return str(auto_path)


def load_checkpoint_object(path: str) -> object:
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        # PyTorch>=2.6 may require explicit unsafe load for older serialized objects.
        return torch.load(path, map_location="cpu", weights_only=False)


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_cifar10_loader(
    data_root: str,
    split: str,
    batch_size: int,
    num_workers: int,
    download: bool,
    device: torch.device,
) -> Tuple[DataLoader, int]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    if split == "train":
        dataset = datasets.CIFAR10(root=data_root, train=True, download=download, transform=transform)
    else:
        dataset = datasets.CIFAR10(root=data_root, train=False, download=download, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    return loader, len(dataset)


def validate_arch(arch: str) -> None:
    if hasattr(models, arch):
        return
    available = sorted(n for n in dir(models) if n.startswith("resnet"))
    raise ValueError(
        f"Unknown torchvision architecture: '{arch}'. "
        f"Try one of: {', '.join(available)}"
    )


def load_vanilla_model(
    arch: str,
    num_classes: int,
    checkpoint: Optional[str],
    image_size: int,
) -> torch.nn.Module:
    model = build_model(
        arch=arch,
        num_classes=num_classes,
        method="vanilla",
        rank=None,
        replaces=None,
        mlconv_format=None,
    )
    if checkpoint:
        ckpt_obj = load_checkpoint_object(checkpoint)
        state_dict = strip_module_prefix(extract_state_dict(ckpt_obj))
        model.load_state_dict(state_dict, strict=True)
    # no-op for vanilla, but keep interface symmetric
    _ = image_size
    return model


def load_method_model(
    checkpoint: Optional[str],
    arch: str,
    num_classes: int,
    method: str,
    rank: Optional[int],
    replaces: Optional[List[str]],
    mlconv_format: str,
    image_size: int,
) -> Tuple[torch.nn.Module, str, Optional[int], Optional[List[str]], Optional[str]]:
    resolved_mlconv_format = None if mlconv_format == "auto" else mlconv_format

    if checkpoint:
        ckpt_obj = load_checkpoint_object(checkpoint)
        state_dict = strip_module_prefix(extract_state_dict(ckpt_obj))
        resolved_method = method if method != "auto" else detect_method_from_state_dict(state_dict)

        model, resolved_rank, resolved_replaces, resolved_mlconv_format = load_checkpoint_into_model(
            arch=arch,
            num_classes=num_classes,
            method=resolved_method,
            state_dict=state_dict,
            rank=rank,
            replaces=replaces,
            image_size=image_size,
            mlconv_format=resolved_mlconv_format,
        )
        return model, resolved_method, resolved_rank, resolved_replaces, resolved_mlconv_format

    if method == "auto":
        raise ValueError(
            "--method cannot be 'auto' when --method_checkpoint is omitted. "
            "Please pass --method explicitly (vanilla|lowrank|mlconv|mtl)."
        )

    model = build_model(
        arch=arch,
        num_classes=num_classes,
        method=method,
        rank=rank,
        replaces=replaces,
        mlconv_format=resolved_mlconv_format,
    )
    return model, method, rank, replaces, resolved_mlconv_format


@torch.no_grad()
def time_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    repeats: int,
    warmup_batches: int,
    max_batches: Optional[int],
    amp: bool,
    include_transfer: bool,
    show_progress: bool = False,
    progress_desc: Optional[str] = None,
) -> Dict[str, float]:
    if repeats <= 0:
        raise ValueError("--repeats must be > 0")
    if warmup_batches < 0:
        raise ValueError("--warmup_batches must be >= 0")
    if max_batches is not None and max_batches <= 0:
        raise ValueError("--max_batches must be > 0 when provided")

    is_cuda = device.type == "cuda"
    model.eval()
    model.to(device)

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
        if amp and is_cuda
        else nullcontext()
    )

    total_batches = len(loader)
    timed_batches_per_repeat = total_batches if max_batches is None else min(total_batches, max_batches)

    # Warmup (not timed)
    if warmup_batches > 0:
        warmup_total = min(total_batches, warmup_batches)
        warmup_pbar = tqdm(
            total=warmup_total,
            desc=f"{progress_desc or 'Timing'} warmup",
            unit="batch",
            leave=False,
            disable=not show_progress,
        )
        warmup_seen = 0
        for images, _ in loader:
            images = images.to(device, non_blocking=is_cuda)
            with autocast_ctx:
                _ = model(images)
            warmup_seen += 1
            warmup_pbar.update(1)
            if warmup_seen >= warmup_batches:
                break
        warmup_pbar.close()
        if is_cuda:
            torch.cuda.synchronize()

    repeat_total_s: List[float] = []
    repeat_per_sample_s: List[float] = []
    samples_per_repeat: List[int] = []
    timing_pbar = tqdm(
        total=repeats * timed_batches_per_repeat,
        desc=progress_desc or "Timing",
        unit="batch",
        leave=True,
        disable=not show_progress,
    )

    for _ in range(repeats):
        total_time_s = 0.0
        total_samples = 0

        for batch_idx, (images, _) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            if include_transfer:
                if is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                images = images.to(device, non_blocking=is_cuda)
                with autocast_ctx:
                    _ = model(images)
                if is_cuda:
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
            else:
                images = images.to(device, non_blocking=is_cuda)
                if is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with autocast_ctx:
                    _ = model(images)
                if is_cuda:
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0

            total_time_s += dt
            total_samples += int(images.size(0))
            timing_pbar.update(1)

        if total_samples == 0:
            raise RuntimeError("No samples were timed. Check --max_batches and dataset loader configuration.")

        repeat_total_s.append(total_time_s)
        repeat_per_sample_s.append(total_time_s / total_samples)
        samples_per_repeat.append(total_samples)
    timing_pbar.close()

    return {
        "total_s_mean": float(mean(repeat_total_s)),
        "total_s_std": float(stdev(repeat_total_s)) if len(repeat_total_s) > 1 else 0.0,
        "per_sample_s_mean": float(mean(repeat_per_sample_s)),
        "per_sample_s_std": float(stdev(repeat_per_sample_s)) if len(repeat_per_sample_s) > 1 else 0.0,
        "samples_per_repeat": float(mean(samples_per_repeat)),
    }


def benchmark_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    input_shape: Tuple[int, int, int, int],
    repeats: int,
    warmup_batches: int,
    max_batches: Optional[int],
    amp: bool,
    include_transfer: bool,
    show_progress: bool = False,
    progress_desc: Optional[str] = None,
) -> Dict[str, object]:
    multiplications = int(round(calculate_model_multiplications(model, input_shape=input_shape)))
    total_params, trainable_params = count_parameters(model)
    timing = time_inference(
        model=model,
        loader=loader,
        device=device,
        repeats=repeats,
        warmup_batches=warmup_batches,
        max_batches=max_batches,
        amp=amp,
        include_transfer=include_transfer,
        show_progress=show_progress,
        progress_desc=progress_desc,
    )
    return {
        "multiplications": multiplications,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "timing": timing,
    }


def _compute_speedups(
    vanilla_mults: int,
    method_mults: int,
    vanilla_per_sample_s: float,
    method_per_sample_s: float,
) -> Dict[str, float]:
    theoretical_speedup = float("inf") if method_mults == 0 else vanilla_mults / method_mults
    impl_speedup = float("inf") if method_per_sample_s == 0 else vanilla_per_sample_s / method_per_sample_s
    latency_reduction = (1.0 - method_per_sample_s / vanilla_per_sample_s) * 100.0
    if vanilla_mults == 0:
        theoretical_reduction = float("nan")
    else:
        theoretical_reduction = (1.0 - method_mults / vanilla_mults) * 100.0
    return {
        "theoretical_speedup": theoretical_speedup,
        "impl_speedup": impl_speedup,
        "latency_reduction": latency_reduction,
        "theoretical_reduction": theoretical_reduction,
    }


def build_cifar10_table_specs(args: argparse.Namespace) -> List[TableSpec]:
    use_checkpoints = not args.no_checkpoints
    return [
        TableSpec(
            group_label=r"Group 1($\approx$30M Parameters)",
            method_label="MTL (Ours)",
            config_label="T=42",
            method="mtl",
            rank=None,
            replaces=list(args.mtl_t42_replaces),
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mtl_t42,
                [
                    "checkpoints/cifar10/best_MTL[T=42]-Resnet101-CIFAR10_model.pth",
                    "output/best_MTL[T=42]-Resnet101-CIFAR10_model.pth",
                    "output/best_MTL[T=43]-Resnet101-CIFAR10_model.pth",
                ],
                "MTL T=42",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 1($\approx$30M Parameters)",
            method_label="MLconv",
            config_label="R=4",
            method="mlconv",
            rank=4,
            replaces=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mlconv_r4,
                [
                    "checkpoints/cifar10/best_MLconv[R=4]-Resnet101-CIFAR10_model.pth",
                    "checkpoints/cifar10/best_MLconv[R=4]-Resnet101-CIFAR10-25_model.pth",
                    "output/best_MLconv[R=4]-Resnet101-CIFAR10_model.pth",
                    "output/best_MLconv[R=4]-Resnet101-CIFAR10-25_model.pth",
                ],
                "MLconv R=4",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 1($\approx$30M Parameters)",
            method_label="LR",
            config_label="K=229",
            method="lowrank",
            rank=229,
            replaces=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_lr_k229,
                [
                    "checkpoints/cifar10/best_LR[K=229]-Resnet101-CIFAR10_model.pth",
                    "output/best_LR[K=229]-Resnet101-CIFAR10_model.pth",
                ],
                "LR K=229",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 2($\approx$35M Parameters)",
            method_label="MTL (Ours)",
            config_label="T=15",
            method="mtl",
            rank=None,
            replaces=list(args.mtl_t15_replaces),
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mtl_t15,
                [
                    "checkpoints/cifar10/best_MTL[T=15]-Resnet101-CIFAR10_model.pth",
                    "output/best_MTL[T=15]-Resnet101-CIFAR10_model.pth",
                    "output/best_MTL[T=16]-Resnet101-CIFAR10_model.pth",
                ],
                "MTL T=15",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 2($\approx$35M Parameters)",
            method_label="MLconv",
            config_label="R=6",
            method="mlconv",
            rank=6,
            replaces=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mlconv_r6,
                [
                    "checkpoints/cifar10/best_MLconv[R=6]-Resnet101-CIFAR10_model.pth",
                    "checkpoints/cifar10/best_MLconv[R=6]-Resnet101-CIFAR10-25_model.pth",
                    "output/best_MLconv[R=6]-Resnet101-CIFAR10_model.pth",
                    "output/best_MLconv[R=6]-Resnet101-CIFAR10-25_model.pth",
                ],
                "MLconv R=6",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 2($\approx$35M Parameters)",
            method_label="LR",
            config_label="K=260",
            method="lowrank",
            rank=260,
            replaces=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_lr_k260,
                [
                    "checkpoints/cifar10/best_LR[K=260]-Resnet101-CIFAR10_model.pth",
                    "checkpoints/cifar10/best_LR[K=260]-Resnet101-CIFAR10-25_model.pth",
                    "output/best_LR[K=260]-Resnet101-CIFAR10_model.pth",
                    "output/best_LR[K=260]-Resnet101-CIFAR10-25_model.pth",
                ],
                "LR K=260",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 3($\approx$40M Parameters)",
            method_label="MTL (Ours)",
            config_label="T=3",
            method="mtl",
            rank=None,
            replaces=list(args.mtl_t3_replaces),
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mtl_t3,
                [
                    "checkpoints/cifar10/best_MTL[T=3]-Resnet101-CIFAR10_model.pth",
                    "output/best_MTL[T=3]-Resnet101-CIFAR10_model.pth",
                    "output/best_MTL[T=4]-Resnet101-CIFAR10_model.pth",
                ],
                "MTL T=3",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 3($\approx$40M Parameters)",
            method_label="MLconv",
            config_label="R=8",
            method="mlconv",
            rank=8,
            replaces=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_mlconv_r8,
                [
                    "checkpoints/cifar10/best_MLconv[R=8]-Resnet101-CIFAR10_model.pth",
                    "checkpoints/cifar10/best_MLconv[R=8]-Resnet101-CIFAR10-25_model.pth",
                    "output/best_MLconv[R=8]-Resnet101-CIFAR10_model.pth",
                    "output/best_MLconv[R=8]-Resnet101-CIFAR10-25_model.pth",
                ],
                "MLconv R=8",
                enabled=use_checkpoints,
            ),
        ),
        TableSpec(
            group_label=r"Group 3($\approx$40M Parameters)",
            method_label="LR",
            config_label="K=300",
            method="lowrank",
            rank=300,
            replaces=None,
            checkpoint=_resolve_table_checkpoint(
                args.table_ckpt_lr_k300,
                [
                    "checkpoints/cifar10/best_LR[K=300]-Resnet101-CIFAR10_model.pth",
                    "checkpoints/cifar10/best_LR[K=300]-Resnet101-CIFAR10-25_model.pth",
                    "output/best_LR[K=300]-Resnet101-CIFAR10_model.pth",
                    "output/best_LR[K=300]-Resnet101-CIFAR10-25_model.pth",
                ],
                "LR K=300",
                enabled=use_checkpoints,
            ),
        ),
    ]


def render_latex_rows(rows: List[Dict[str, object]], decimals: int) -> str:
    lines: List[str] = []
    current_group = None
    for row in rows:
        group = str(row["group_label"])
        if group != current_group:
            if current_group is not None:
                lines.append(r"\addlinespace")
                lines.append(r"\hline")
            lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{group}}}}} \\")
            lines.append(r"\addlinespace")
            current_group = group

        theory = float(row["theory_speedup"])
        impl = float(row["impl_speedup"])
        lines.append(
            f"{row['method_label']} & {row['config_label']} & "
            f"{theory:.{decimals}f}$\\times$ & {impl:.{decimals}f}$\\times$ \\\\"
        )

    return "\n".join(lines)


def run_single_mode(args: argparse.Namespace, device: torch.device) -> None:
    if args.no_checkpoints:
        method_ckpt = None
        vanilla_ckpt = None
        print("[single] --no_checkpoints enabled: skipping all checkpoint loading.")
    else:
        method_ckpt = _resolve_existing_optional_path(args.method_checkpoint, "--method_checkpoint")
        vanilla_ckpt = _resolve_existing_optional_path(args.vanilla_checkpoint, "--vanilla_checkpoint")

    loader, dataset_size = build_cifar10_loader(
        data_root=args.data_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
        device=device,
    )

    vanilla_model = load_vanilla_model(
        arch=args.arch,
        num_classes=args.num_classes,
        checkpoint=str(vanilla_ckpt) if vanilla_ckpt else None,
        image_size=args.image_size,
    )
    method_model, resolved_method, resolved_rank, resolved_replaces, resolved_mlconv_format = load_method_model(
        checkpoint=str(method_ckpt) if method_ckpt else None,
        arch=args.arch,
        num_classes=args.num_classes,
        method=args.method,
        rank=args.rank,
        replaces=args.replaces,
        mlconv_format=args.mlconv_format,
        image_size=args.image_size,
    )

    input_shape = (1, 3, args.image_size, args.image_size)
    vanilla_stats = benchmark_model(
        model=vanilla_model,
        loader=loader,
        device=device,
        input_shape=input_shape,
        repeats=args.repeats,
        warmup_batches=args.warmup_batches,
        max_batches=args.max_batches,
        amp=args.amp,
        include_transfer=args.include_transfer,
        show_progress=not args.disable_tqdm,
        progress_desc="Vanilla",
    )
    method_stats = benchmark_model(
        model=method_model,
        loader=loader,
        device=device,
        input_shape=input_shape,
        repeats=args.repeats,
        warmup_batches=args.warmup_batches,
        max_batches=args.max_batches,
        amp=args.amp,
        include_transfer=args.include_transfer,
        show_progress=not args.disable_tqdm,
        progress_desc="Method",
    )

    speed = _compute_speedups(
        vanilla_mults=int(vanilla_stats["multiplications"]),
        method_mults=int(method_stats["multiplications"]),
        vanilla_per_sample_s=float(vanilla_stats["timing"]["per_sample_s_mean"]),
        method_per_sample_s=float(method_stats["timing"]["per_sample_s_mean"]),
    )

    print("\n=== Setup ===")
    print(f"Arch: {args.arch} | Num classes: {args.num_classes}")
    print(f"Dataset: CIFAR-10 {args.split} | Total samples: {dataset_size:,}")
    print(f"Device: {device} | Batch size: {args.batch_size} | Repeats: {args.repeats}")
    if args.max_batches is not None:
        print(f"Max batches per repeat: {args.max_batches}")
    print(f"Include transfer: {args.include_transfer} | AMP: {args.amp}")

    print("\n=== Vanilla ===")
    print(f"Checkpoint: {vanilla_ckpt if vanilla_ckpt else 'None (random init)'}")
    print(f"Parameters: total={int(vanilla_stats['total_params']):,} | trainable={int(vanilla_stats['trainable_params']):,}")
    print(f"Theoretical multiplications per sample: {int(vanilla_stats['multiplications']):,}")
    print(
        f"Total inference time: {float(vanilla_stats['timing']['total_s_mean']):.6f} s "
        f"(std {float(vanilla_stats['timing']['total_s_std']):.6f})"
    )
    print(
        f"Average inference time per sample: {float(vanilla_stats['timing']['per_sample_s_mean']):.9f} s "
        f"({float(vanilla_stats['timing']['per_sample_s_mean']) * 1000.0:.6f} ms)"
    )

    print("\n=== Method ===")
    print(f"Checkpoint: {method_ckpt if method_ckpt else 'None (random init from args)'}")
    print(f"Resolved method: {resolved_method}")
    if resolved_rank is not None:
        print(f"Resolved rank: {resolved_rank}")
    if resolved_mlconv_format is not None:
        print(f"Resolved MLConv format: {resolved_mlconv_format}")
    if resolved_replaces:
        print(f"Resolved replaces ({len(resolved_replaces)}): {resolved_replaces}")
    print(f"Parameters: total={int(method_stats['total_params']):,} | trainable={int(method_stats['trainable_params']):,}")
    print(f"Theoretical multiplications per sample: {int(method_stats['multiplications']):,}")
    print(
        f"Total inference time: {float(method_stats['timing']['total_s_mean']):.6f} s "
        f"(std {float(method_stats['timing']['total_s_std']):.6f})"
    )
    print(
        f"Average inference time per sample: {float(method_stats['timing']['per_sample_s_mean']):.9f} s "
        f"({float(method_stats['timing']['per_sample_s_mean']) * 1000.0:.6f} ms)"
    )

    print("\n=== Speed-up ===")
    print(f"Speed-up (vanilla / method): {speed['impl_speedup']:.6f}x")
    if speed["latency_reduction"] >= 0:
        print(f"Latency reduction vs vanilla: {speed['latency_reduction']:.2f}%")
    else:
        print(f"Latency increase vs vanilla: {-speed['latency_reduction']:.2f}%")
    print(f"Theoretical speed-up (vanilla / method): {speed['theoretical_speedup']:.6f}x")
    if int(vanilla_stats["multiplications"]) == 0:
        print("Theoretical reduction vs vanilla: N/A (vanilla multiplications is 0)")
    elif speed["theoretical_reduction"] >= 0:
        print(f"Theoretical reduction vs vanilla: {speed['theoretical_reduction']:.2f}%")
    else:
        print(f"Theoretical increase vs vanilla: {-speed['theoretical_reduction']:.2f}%")


def run_table_mode(args: argparse.Namespace, device: torch.device) -> None:
    if args.no_checkpoints:
        vanilla_ckpt = None
        print("[table] --no_checkpoints enabled: using architecture-only models for all rows.")
    else:
        vanilla_ckpt = _resolve_existing_optional_path(args.vanilla_checkpoint, "--vanilla_checkpoint")
    if vanilla_ckpt is None and not args.no_checkpoints:
        vanilla_ckpt = _first_existing_path(
            [
                "checkpoints/cifar10/best_Resnet101-CIFAR10_model.pth",
                "checkpoints/cifar10/best_Resnet101-CIFAR10-25_model.pth",
                "output/best_Resnet101-CIFAR10_model.pth",
                "output/best_ResNet101-CIFAR10_model.pth",
            ]
        )
        if vanilla_ckpt is not None:
            print(f"[table] Baseline: using checkpoint {vanilla_ckpt}")
        else:
            print("[table] Baseline: no checkpoint found, using architecture-only vanilla model.")

    loader, dataset_size = build_cifar10_loader(
        data_root=args.data_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
        device=device,
    )

    input_shape = (1, 3, args.image_size, args.image_size)
    vanilla_model = load_vanilla_model(
        arch=args.arch,
        num_classes=args.num_classes,
        checkpoint=str(vanilla_ckpt) if vanilla_ckpt else None,
        image_size=args.image_size,
    )

    print("Timing baseline (vanilla) model...")
    vanilla_stats = benchmark_model(
        model=vanilla_model,
        loader=loader,
        device=device,
        input_shape=input_shape,
        repeats=args.repeats,
        warmup_batches=args.warmup_batches,
        max_batches=args.max_batches,
        amp=args.amp,
        include_transfer=args.include_transfer,
        show_progress=not args.disable_tqdm,
        progress_desc="Vanilla",
    )

    specs = build_cifar10_table_specs(args)
    rows: List[Dict[str, object]] = []

    for spec in specs:
        print(f"Timing {spec.method_label} {spec.config_label} ...")
        method_ckpt = spec.checkpoint
        try:
            method_model, resolved_method, resolved_rank, resolved_replaces, _ = load_method_model(
                checkpoint=method_ckpt,
                arch=args.arch,
                num_classes=args.num_classes,
                method=spec.method,
                rank=spec.rank,
                replaces=spec.replaces,
                mlconv_format=spec.mlconv_format,
                image_size=args.image_size,
            )
        except Exception as exc:  # noqa: BLE001
            if method_ckpt is None:
                raise
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
            print(
                f"[table] {spec.method_label} {spec.config_label}: failed to load checkpoint {method_ckpt}. "
                f"Retrying without checkpoint. Error: {reason}"
            )
            method_ckpt = None
            method_model, resolved_method, resolved_rank, resolved_replaces, _ = load_method_model(
                checkpoint=None,
                arch=args.arch,
                num_classes=args.num_classes,
                method=spec.method,
                rank=spec.rank,
                replaces=spec.replaces,
                mlconv_format=spec.mlconv_format,
                image_size=args.image_size,
            )
        method_stats = benchmark_model(
            model=method_model,
            loader=loader,
            device=device,
            input_shape=input_shape,
            repeats=args.repeats,
            warmup_batches=args.warmup_batches,
            max_batches=args.max_batches,
            amp=args.amp,
            include_transfer=args.include_transfer,
            show_progress=not args.disable_tqdm,
            progress_desc=f"{spec.method_label} {spec.config_label}",
        )
        speed = _compute_speedups(
            vanilla_mults=int(vanilla_stats["multiplications"]),
            method_mults=int(method_stats["multiplications"]),
            vanilla_per_sample_s=float(vanilla_stats["timing"]["per_sample_s_mean"]),
            method_per_sample_s=float(method_stats["timing"]["per_sample_s_mean"]),
        )
        rows.append(
            {
                "group_label": spec.group_label,
                "method_label": spec.method_label,
                "config_label": spec.config_label,
                "method": resolved_method,
                "rank": resolved_rank,
                "replaces": resolved_replaces,
                "checkpoint": method_ckpt,
                "total_params": method_stats["total_params"],
                "trainable_params": method_stats["trainable_params"],
                "multiplications": method_stats["multiplications"],
                "per_sample_s_mean": method_stats["timing"]["per_sample_s_mean"],
                "theory_speedup": speed["theoretical_speedup"],
                "impl_speedup": speed["impl_speedup"],
            }
        )

    print("\n=== Setup ===")
    print(f"Arch: {args.arch} | Num classes: {args.num_classes}")
    print(f"Dataset: CIFAR-10 {args.split} | Total samples: {dataset_size:,}")
    print(f"Device: {device} | Batch size: {args.batch_size} | Repeats: {args.repeats}")
    if args.max_batches is not None:
        print(f"Max batches per repeat: {args.max_batches}")
    print(f"Include transfer: {args.include_transfer} | AMP: {args.amp}")

    print("\n=== Baseline (Vanilla) ===")
    print(f"Checkpoint: {vanilla_ckpt if vanilla_ckpt else 'None (random init)'}")
    print(f"Parameters: total={int(vanilla_stats['total_params']):,} | trainable={int(vanilla_stats['trainable_params']):,}")
    print(f"Theoretical multiplications per sample: {int(vanilla_stats['multiplications']):,}")
    print(
        f"Average inference time per sample: {float(vanilla_stats['timing']['per_sample_s_mean']) * 1000.0:.6f} ms "
        f"(std {float(vanilla_stats['timing']['per_sample_s_std']) * 1000.0:.6f})"
    )

    print("\n=== Table Values (Normalized to Vanilla) ===")
    for row in rows:
        print(
            f"{row['group_label']} | {row['method_label']} {row['config_label']} | "
            f"Theory={float(row['theory_speedup']):.{args.table_decimals}f}x | "
            f"Implementation={float(row['impl_speedup']):.{args.table_decimals}f}x | "
            f"Params={int(row['total_params']):,}"
        )

    latex_rows = render_latex_rows(rows, decimals=args.table_decimals)
    print("\n=== LaTeX Rows ===")
    print(latex_rows)

    if args.table_output:
        output_path = Path(args.table_output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(latex_rows + "\n", encoding="utf-8")
        print(f"\nSaved LaTeX rows to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "CIFAR-10 speed comparison utilities. "
            "Use --mode single for vanilla-vs-one-method, or --mode table "
            "to generate the CVPR table rows (Groups 1/2/3)."
        )
    )
    parser.add_argument("--mode", type=str, default="single", choices=["single", "table"], help="Benchmark mode.")
    parser.add_argument("--arch", type=str, default="resnet101", help="Torchvision architecture, e.g. resnet18/resnet50/resnet101.")
    parser.add_argument("--num_classes", type=int, default=10, help="Number of classes.")
    parser.add_argument("--image_size", type=int, default=32, help="Input size used for MTL lazy init.")

    parser.add_argument(
        "--vanilla_checkpoint",
        type=str,
        default=None,
        help="Optional vanilla checkpoint path. If omitted, vanilla model uses random-initialized weights.",
    )
    parser.add_argument(
        "--method_checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path for comparison method. If omitted, method model is built from --method/--rank/--replaces.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=["auto", "vanilla", "lowrank", "mlconv", "mtl"],
        help="Method for --method_checkpoint. Use auto to infer from checkpoint keys.",
    )
    parser.add_argument("--rank", type=int, default=None, help="Rank for lowrank/mlconv (auto-inferred when possible).")
    parser.add_argument("--replaces", nargs="+", default=None, help="MTL replace module names (auto-inferred when possible).")
    parser.add_argument(
        "--mlconv_format",
        type=str,
        default="auto",
        choices=["auto", "tensorized", "legacy_separable"],
        help="MLConv checkpoint format.",
    )

    parser.add_argument("--data_root", type=str, default="./data", help="CIFAR-10 root.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"], help="Dataset split to time.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size. Use 1 for the paper speed table.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if missing.")

    parser.add_argument("--repeats", type=int, default=3, help="Number of timed full-dataset passes per model.")
    parser.add_argument("--warmup_batches", type=int, default=10, help="Warmup batches before timing each model.")
    parser.add_argument("--max_batches", type=int, default=None, help="Optionally time only first N batches.")
    parser.add_argument("--include_transfer", action="store_true", help="Include host->device transfer in timing.")
    parser.add_argument("--amp", action="store_true", help="Enable FP16 autocast on CUDA.")
    parser.add_argument("--disable_tqdm", action="store_true", help="Disable tqdm progress bars during timing.")
    parser.add_argument("--cudnn_benchmark", action="store_true", help="Enable cudnn benchmark mode.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--no_checkpoints",
        action="store_true",
        help="Force architecture-only benchmarking (do not load any checkpoint).",
    )
    parser.add_argument(
        "--table_decimals",
        type=int,
        default=3,
        help="Decimals for Theory/Implementation speedups in generated table rows.",
    )
    parser.add_argument(
        "--table_output",
        type=str,
        default=None,
        help="Optional output path for generated LaTeX table rows in --mode table.",
    )

    parser.add_argument("--mtl_t3_replaces", nargs="+", default=DEFAULT_MTL_T3_REPLACES, help="MTL replaces for T=3 row.")
    parser.add_argument("--mtl_t15_replaces", nargs="+", default=DEFAULT_MTL_T15_REPLACES, help="MTL replaces for T=15 row.")
    parser.add_argument("--mtl_t42_replaces", nargs="+", default=DEFAULT_MTL_T42_REPLACES, help="MTL replaces for T=42 row.")

    parser.add_argument("--table_ckpt_mtl_t42", type=str, default=None, help="Optional checkpoint override for MTL T=42.")
    parser.add_argument("--table_ckpt_mlconv_r4", type=str, default=None, help="Optional checkpoint override for MLconv R=4.")
    parser.add_argument("--table_ckpt_lr_k229", type=str, default=None, help="Optional checkpoint override for LR K=229.")
    parser.add_argument("--table_ckpt_mtl_t15", type=str, default=None, help="Optional checkpoint override for MTL T=15.")
    parser.add_argument("--table_ckpt_mlconv_r6", type=str, default=None, help="Optional checkpoint override for MLconv R=6.")
    parser.add_argument("--table_ckpt_lr_k260", type=str, default=None, help="Optional checkpoint override for LR K=260.")
    parser.add_argument("--table_ckpt_mtl_t3", type=str, default=None, help="Optional checkpoint override for MTL T=3.")
    parser.add_argument("--table_ckpt_mlconv_r8", type=str, default=None, help="Optional checkpoint override for MLconv R=8.")
    parser.add_argument("--table_ckpt_lr_k300", type=str, default=None, help="Optional checkpoint override for LR K=300.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_arch(args.arch)

    device = torch.device(args.device)
    if args.cudnn_benchmark and device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.mode == "table":
        run_table_mode(args, device)
    else:
        run_single_mode(args, device)


if __name__ == "__main__":
    main()
