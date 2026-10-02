import argparse
import math
import os
import random
import time
from itertools import islice
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import SGD
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler, Subset
from torch.utils.data._utils.collate import default_collate
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode, v2
from tqdm import tqdm

from src.lowrank import do_cnn2lowrank
from src.mlconv import do_cnn2mlconv
from src.mtl import do_cnn2mtl
from src.mtl.mtl import MTL
from utils.replacement_selection import compute_normalized_effective_rank, load_state_dict_from_checkpoint

try:
    import wandb
except ImportError:  # pragma: no cover - depends on local environment
    wandb = None

try:
    from thop import profile
except ImportError:  # pragma: no cover - optional dependency
    profile = None


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NORM_MODULES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)
METHOD_CHOICES = ("auto", "vanilla", "lowrank", "lr", "mlconv", "dmtl", "rkmtl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ResNet-50 on ImageNet-1K with vanilla, LR, MLconv, D-MTL, or Rk-MTL."
    )
    parser.add_argument("--data_dir", type=str, default="/work/datasets/imagenet1k", help="ImageNet root with train/ and val/.")
    parser.add_argument("--output_dir", type=str, default="output/imagenet1k", help="Base output directory.")
    parser.add_argument("--exp_name", type=str, default="ResNet50-ImageNet1K", help="Experiment name.")
    parser.add_argument("--wandb_project", type=str, default="LR-MTL[IEEE-TAI]", help="W&B project.")
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B logging.")

    parser.add_argument("--method", type=str, default="auto", choices=METHOD_CHOICES, help="Training method. Defaults to inferring from --K, --R, --T, or --tau.")
    parser.add_argument("--K", type=int, default=None, help="Low-rank rank K.")
    parser.add_argument("--R", type=int, default=None, help="MLconv rank R.")
    parser.add_argument("--T", type=int, default=0, help="For D-MTL: replace the last T Conv2d modules.")
    parser.add_argument("--tau", type=float, default=None, help="For Rk-MTL: normalized effective-rank threshold.")
    parser.add_argument(
        "--selection_checkpoint",
        type=str,
        default="checkpoints/imagenet1k/best_ResNet50-ImageNet1k.pt",
        help="Vanilla checkpoint used to score layers for Rk-MTL.",
    )
    parser.add_argument("--replaces", nargs="+", default=[], help="Optional manual replacement list for D-MTL.")
    parser.add_argument("--skip_1x1", action="store_true", help="For D-MTL: skip 1x1 convs when selecting/replacing T layers.")
    parser.add_argument("--rkmtl_include_stem", action="store_true", help="Allow Rk-MTL to consider stem conv1. Default excludes it.")
    parser.add_argument("--rkmtl_include_downsample", action="store_true", help="Allow Rk-MTL to consider downsample shortcut convs. Default excludes them.")

    parser.add_argument("--batch_size", type=int, default=128, help="Per-process batch size.")
    parser.add_argument("--epochs", type=int, default=90, help="Training epochs.")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers per process.")
    parser.add_argument("--seed", type=int, default=2505, help="Random seed.")
    parser.add_argument("--print_freq", type=int, default=50, help="Progress bar update frequency in steps.")

    parser.add_argument("--opt", type=str, default="sgd", choices=("sgd",), help="Optimizer.")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum.")
    parser.add_argument("--lr", type=float, default=0.1, help="Reference learning rate.")
    parser.add_argument("--reference_batch_size", type=int, default=128, help="Reference per-GPU batch size for LR scaling.")
    parser.add_argument("--reference_world_size", type=int, default=2, help="Reference GPU count for LR scaling.")
    parser.add_argument("--lr_scheduler", type=str, default="cosineannealinglr", choices=("cosineannealinglr",), help="LR scheduler.")
    parser.add_argument("--lr_warmup_epochs", type=int, default=0, help="Warmup epochs.")
    parser.add_argument("--lr_warmup_method", type=str, default="linear", choices=("linear",), help="Warmup method.")
    parser.add_argument("--lr_warmup_decay", type=float, default=0.01, help="Warmup start factor.")

    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--norm_weight_decay", type=float, default=1e-4, help="Weight decay for normalization parameters.")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing.")
    parser.add_argument("--mixup_alpha", type=float, default=0.0, help="MixUp alpha.")
    parser.add_argument("--cutmix_alpha", type=float, default=0.0, help="CutMix alpha.")
    parser.add_argument("--auto_augment", type=str, default="", help="Use 'ta_wide' to enable TrivialAugmentWide.")
    parser.add_argument("--random_erase", type=float, default=0.0, help="Random erase probability.")
    parser.add_argument("--ra_sampler", action=argparse.BooleanOptionalAction, default=False, help="Use repeated augmentation sampler.")
    parser.add_argument("--ra_reps", type=int, default=1, help="Repeated augmentation repetitions.")

    parser.add_argument("--model_ema", action=argparse.BooleanOptionalAction, default=False, help="Use EMA model for evaluation.")
    parser.add_argument("--model_ema_steps", type=int, default=32, help="EMA update interval in optimizer steps.")
    parser.add_argument("--model_ema_decay", type=float, default=0.99998, help="EMA decay.")

    parser.add_argument("--interpolation", type=str, default="bilinear", help="Resize interpolation: bilinear or bicubic.")
    parser.add_argument("--train_crop_size", type=int, default=224, help="Train crop size.")
    parser.add_argument("--val_resize_size", type=int, default=256, help="Validation resize size.")
    parser.add_argument("--val_crop_size", type=int, default=224, help="Validation crop size.")

    parser.add_argument("--train_subset", type=int, default=0, help="Use a subset of train samples for quick checks.")
    parser.add_argument("--val_subset", type=int, default=0, help="Use a subset of val samples for quick checks.")
    parser.add_argument("--max_train_steps", type=int, default=0, help="Stop each training epoch after this many steps.")
    parser.add_argument("--max_val_steps", type=int, default=0, help="Stop validation after this many steps.")
    parser.add_argument("--latency_batches", type=int, default=10, help="Validation batches used for latency.")
    parser.add_argument("--dry_run", action="store_true", help="Build the model, initialize dynamic layers, print params, and exit.")
    return parser.parse_args()


def normalize_method(method: str) -> str:
    return "lowrank" if method == "lr" else method


def infer_method(args: argparse.Namespace) -> str:
    if args.method != "auto":
        return normalize_method(args.method)

    active = []
    if args.K is not None:
        active.append("lowrank")
    if args.R is not None:
        active.append("mlconv")
    if args.T > 0:
        active.append("dmtl")
    if args.tau is not None:
        active.append("rkmtl")
    if len(active) > 1:
        raise ValueError(f"Ambiguous method arguments: {active}. Use only one of --K, --R, --T, or --tau.")
    return active[0] if active else "vanilla"


def validate_method_args(args: argparse.Namespace, method: str) -> None:
    if args.K is not None and method != "lowrank":
        raise ValueError("--K is only valid for lowrank training.")
    if args.R is not None and method != "mlconv":
        raise ValueError("--R is only valid for MLconv training.")
    if args.T > 0 and method != "dmtl":
        raise ValueError("--T is only valid for D-MTL training.")
    if args.tau is not None and method != "rkmtl":
        raise ValueError("--tau is only valid for Rk-MTL training.")
    if args.replaces and method != "dmtl":
        raise ValueError("--replaces is only supported for D-MTL in this script.")
    if method == "lowrank" and args.K is None:
        raise ValueError("Provide --K for lowrank training.")
    if method == "mlconv" and args.R is None:
        raise ValueError("Provide --R for MLconv training.")
    if method == "dmtl" and args.T <= 0 and not args.replaces:
        raise ValueError("Provide --T or --replaces for D-MTL training.")
    if method == "rkmtl":
        if args.tau is None:
            raise ValueError("Provide --tau for Rk-MTL training.")
        if not (0.0 <= args.tau <= 1.0):
            raise ValueError("--tau must be in [0, 1].")
        if not args.selection_checkpoint:
            raise ValueError("Provide --selection_checkpoint for Rk-MTL training.")


def is_distributed() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed() -> Tuple[bool, int, int, int, torch.device]:
    if not is_distributed():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 1, 0, device

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return True, rank, world_size, local_rank, device


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def set_seed(seed: int, rank: int) -> None:
    full_seed = seed + rank
    random.seed(full_seed)
    np.random.seed(full_seed)
    torch.manual_seed(full_seed)
    torch.cuda.manual_seed_all(full_seed)


def list_named_conv2d_layers(
    model: nn.Module,
    include_1x1: bool = True,
    include_stem: bool = True,
    include_downsample: bool = True,
) -> List[Tuple[str, nn.Conv2d]]:
    layers = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        if not include_stem and name == "conv1":
            continue
        if not include_downsample and ".downsample." in name:
            continue
        if not include_1x1 and module.kernel_size == (1, 1):
            continue
        layers.append((name, module))
    return layers


def select_last_names(named_layers: List[Tuple[str, nn.Conv2d]], count: int) -> List[str]:
    if count < 0:
        raise ValueError("--T must be non-negative.")
    if count == 0:
        return []
    return [name for name, _ in named_layers[-count:]]


def select_rkmtl_layers(
    model: nn.Module,
    checkpoint_path: str,
    tau: float,
    include_stem: bool,
    include_downsample: bool,
) -> Tuple[List[str], List[Tuple[str, float]], int, int]:
    eligible_names = {
        name
        for name, _ in list_named_conv2d_layers(
            model,
            include_1x1=False,
            include_stem=include_stem,
            include_downsample=include_downsample,
        )
    }
    state_dict = load_state_dict_from_checkpoint(checkpoint_path)
    below_rows: List[Tuple[str, float]] = []
    selected_rows: List[Tuple[str, float]] = []

    for key, tensor in state_dict.items():
        if not (key.endswith(".weight") and isinstance(tensor, torch.Tensor) and tensor.ndim == 4):
            continue
        if tuple(int(x) for x in tensor.shape[-2:]) == (1, 1):
            continue
        layer_name = key.removesuffix(".weight")
        value = compute_normalized_effective_rank(tensor)
        if value < tau:
            below_rows.append((layer_name, value))
            if layer_name in eligible_names:
                selected_rows.append((layer_name, value))

    selected_names = [name for name, _ in selected_rows]
    skipped_below_threshold = len(below_rows) - len(selected_rows)
    return selected_names, selected_rows, len(below_rows), skipped_below_threshold


def build_model(args: argparse.Namespace, method: str) -> Tuple[nn.Module, List[str], List[Tuple[str, float]]]:
    model = models.resnet50(weights=None, num_classes=1000)
    selected_scores: List[Tuple[str, float]] = []

    if method == "vanilla":
        selected = []
    elif method == "lowrank":
        selected = []
        model = do_cnn2lowrank(model=model, rank=int(args.K))
    elif method == "mlconv":
        selected = []
        model = do_cnn2mlconv(model=model, rank=int(args.R))
    elif method == "dmtl":
        if args.replaces:
            selected = list(args.replaces)
            if args.skip_1x1:
                modules = dict(model.named_modules())
                selected = [
                    name
                    for name in selected
                    if name in modules and isinstance(modules[name], nn.Conv2d) and modules[name].kernel_size != (1, 1)
                ]
        else:
            selected = select_last_names(
                list_named_conv2d_layers(model, include_1x1=not args.skip_1x1),
                int(args.T),
            )
        model = do_cnn2mtl(model=model, replaces=selected, skip_1x1_replacement=args.skip_1x1)
    elif method == "rkmtl":
        selected, selected_scores, below_count, skipped_count = select_rkmtl_layers(
            model=model,
            checkpoint_path=args.selection_checkpoint,
            tau=float(args.tau),
            include_stem=args.rkmtl_include_stem,
            include_downsample=args.rkmtl_include_downsample,
        )
        args.rkmtl_below_threshold = below_count
        args.rkmtl_skipped_below_threshold = skipped_count
        model = do_cnn2mtl(model=model, replaces=selected, skip_1x1_replacement=True)
    else:
        raise ValueError(f"Unsupported method: {method}")

    return model, selected, selected_scores


def get_interpolation(name: str) -> InterpolationMode:
    name = name.lower()
    if name == "bicubic":
        return InterpolationMode.BICUBIC
    return InterpolationMode.BILINEAR


def build_transforms(args: argparse.Namespace) -> Tuple[transforms.Compose, transforms.Compose]:
    interpolation = get_interpolation(args.interpolation)
    train_ops = [
        transforms.RandomResizedCrop(args.train_crop_size, interpolation=interpolation),
        transforms.RandomHorizontalFlip(),
    ]
    if args.auto_augment == "ta_wide":
        train_ops.append(transforms.TrivialAugmentWide(interpolation=interpolation))
    train_ops.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    if args.random_erase > 0:
        train_ops.append(transforms.RandomErasing(p=args.random_erase))

    val_ops = [
        transforms.Resize(args.val_resize_size, interpolation=interpolation),
        transforms.CenterCrop(args.val_crop_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(train_ops), transforms.Compose(val_ops)


def maybe_subset_dataset(dataset: torch.utils.data.Dataset, subset_size: int, seed: int) -> torch.utils.data.Dataset:
    if subset_size <= 0 or subset_size >= len(dataset):
        return dataset
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    return Subset(dataset, indices)


class RASampler(torch.utils.data.Sampler):
    def __init__(self, dataset, num_replicas: int, rank: int, shuffle: bool = True, repetitions: int = 3, seed: int = 0):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.repetitions = repetitions
        self.seed = seed
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * self.repetitions / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        if len(self.dataset) >= 256:
            self.num_selected_samples = max(1, int(math.floor(len(self.dataset) // 256 * 256 / self.num_replicas)))
        else:
            self.num_selected_samples = max(1, int(math.ceil(len(self.dataset) / self.num_replicas)))

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.dataset), generator=generator).tolist() if self.shuffle else list(range(len(self.dataset)))

        repeated = []
        for index in indices:
            repeated.extend([index] * self.repetitions)

        if len(repeated) < self.total_size:
            repeated += repeated[: self.total_size - len(repeated)]
        else:
            repeated = repeated[: self.total_size]

        repeated = repeated[self.rank : self.total_size : self.num_replicas]
        return iter(repeated[: self.num_selected_samples])

    def __len__(self) -> int:
        return self.num_selected_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class MixupCutmixCollate:
    def __init__(self, num_classes: int, mixup_alpha: float, cutmix_alpha: float, label_smoothing: float):
        transforms_list = []
        if mixup_alpha > 0:
            transforms_list.append(v2.MixUp(alpha=mixup_alpha, num_classes=num_classes))
        if cutmix_alpha > 0:
            transforms_list.append(v2.CutMix(alpha=cutmix_alpha, num_classes=num_classes))
        self.transform = v2.RandomChoice(transforms_list) if transforms_list else None
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing

    def __call__(self, batch):
        images, targets = default_collate(batch)
        if self.transform is None:
            return images, targets
        images, targets = self.transform(images, targets)
        if self.label_smoothing > 0 and targets.ndim == 2:
            targets = targets * (1.0 - self.label_smoothing) + self.label_smoothing / self.num_classes
        return images, targets


def build_dataloaders(args: argparse.Namespace, distributed: bool, rank: int, world_size: int):
    train_transform, val_transform = build_transforms(args)
    train_dataset = datasets.ImageFolder(Path(args.data_dir) / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(Path(args.data_dir) / "val", transform=val_transform)

    train_dataset = maybe_subset_dataset(train_dataset, args.train_subset, args.seed)
    val_dataset = maybe_subset_dataset(val_dataset, args.val_subset, args.seed + 1)

    if args.ra_sampler:
        train_sampler = RASampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, repetitions=args.ra_reps, seed=args.seed)
    elif distributed:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    else:
        train_sampler = RandomSampler(train_dataset)

    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if distributed else SequentialSampler(val_dataset)
    train_collate = MixupCutmixCollate(
        num_classes=1000,
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        label_smoothing=args.label_smoothing,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        collate_fn=train_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    return train_loader, val_loader, train_sampler


def initialize_dynamic_layers(model: nn.Module, device: torch.device, crop_size: int) -> None:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        dummy = torch.randn(1, 3, crop_size, crop_size, device=device)
        model(dummy)
    model.train(was_training)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_mtl_replaced_convs(model: nn.Module) -> int:
    return sum(1 for module in model.modules() if isinstance(module, MTL))


def build_param_groups(model: nn.Module, args: argparse.Namespace):
    norm_params = []
    other_params = []
    seen = set()
    for module in model.modules():
        is_norm = isinstance(module, NORM_MODULES)
        for param in module.parameters(recurse=False):
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if is_norm:
                norm_params.append(param)
            else:
                other_params.append(param)
    return [
        {"params": other_params, "weight_decay": args.weight_decay},
        {"params": norm_params, "weight_decay": args.norm_weight_decay},
    ]


def compute_effective_lr(args: argparse.Namespace, world_size: int) -> float:
    global_batch = args.batch_size * world_size
    reference_global_batch = args.reference_batch_size * args.reference_world_size
    return args.lr * global_batch / reference_global_batch


def build_scheduler(optimizer: torch.optim.Optimizer, steps_per_epoch: int, args: argparse.Namespace):
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(total_steps, args.lr_warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            progress = float(step + 1) / float(max(1, warmup_steps))
            return args.lr_warmup_decay + progress * (1.0 - args.lr_warmup_decay)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_ema_model(model: nn.Module, device: torch.device, args: argparse.Namespace):
    if not args.model_ema:
        return None
    return AveragedModel(
        model,
        device=device,
        multi_avg_fn=get_ema_multi_avg_fn(args.model_ema_decay),
        use_buffers=True,
    )


def soft_target_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    return -(targets * log_probs).sum(dim=1).mean()


def classification_loss(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    if targets.ndim == 2:
        return soft_target_cross_entropy(logits, targets)
    return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1, 5)) -> List[torch.Tensor]:
    maxk = max(topk)
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [correct[:k].reshape(-1).float().sum() for k in topk]


def profile_model(model: nn.Module, device: torch.device, image_size: int) -> Dict[str, float]:
    if profile is None:
        return {"gmacs": float("nan")}
    was_training = model.training
    model.eval()
    with torch.no_grad():
        dummy = torch.randn(1, 3, image_size, image_size, device=device)
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
    if was_training:
        model.train()
    return {"gmacs": float(macs) / 1e9}


def compute_runtime_gflops(gmacs: float, latency_ms_per_image: float) -> float:
    if math.isnan(gmacs) or latency_ms_per_image <= 0:
        return float("nan")
    return (2.0 * gmacs) / (latency_ms_per_image / 1000.0)


def reduce_tensor(values: List[float], device: torch.device) -> torch.Tensor:
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def train_one_epoch(model, model_without_ddp, ema_model, optimizer, scheduler, loader, sampler, device, args, epoch: int):
    model.train()
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)

    total_loss = 0.0
    total_samples = 0
    num_steps = 0
    last_ema_update = 0
    total_steps = args.max_train_steps if args.max_train_steps > 0 else len(loader)
    use_progress = not dist.is_initialized() or dist.get_rank() == 0
    progress = tqdm(islice(loader, total_steps), total=total_steps, desc=f"Epoch {epoch + 1}/{args.epochs} [train]", disable=not use_progress)

    for step, (images, targets) in enumerate(progress):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = classification_loss(logits, targets, args.label_smoothing)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if ema_model is not None and (((step + 1) % args.model_ema_steps == 0) or (step + 1 == len(loader))):
            ema_model.update_parameters(model_without_ddp)
            last_ema_update = step + 1

        batch_size = images.size(0)
        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
        num_steps += 1

        if use_progress and args.print_freq > 0 and step % args.print_freq == 0:
            progress.set_postfix(loss=f"{float(loss.detach()):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

    if use_progress:
        progress.close()
    if ema_model is not None and num_steps > 0 and last_ema_update == 0:
        ema_model.update_parameters(model_without_ddp)

    reduced = reduce_tensor([total_loss, total_samples, num_steps], device)
    total_loss, total_samples, num_steps = reduced.tolist()
    return {
        "train_loss": total_loss / max(1.0, total_samples),
        "train_steps": int(num_steps),
        "lr": optimizer.param_groups[0]["lr"],
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device, args: argparse.Namespace) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    sample_sum = 0.0
    latency_time = 0.0
    latency_images = 0.0
    total_steps = args.max_val_steps if args.max_val_steps > 0 else len(loader)
    use_progress = not dist.is_initialized() or dist.get_rank() == 0
    progress = tqdm(islice(loader, total_steps), total=total_steps, desc="Validation", disable=not use_progress)

    for step, (images, targets) in enumerate(progress):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        measure_latency = step < args.latency_batches
        if measure_latency and device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        logits = model(images)
        if measure_latency and device.type == "cuda":
            torch.cuda.synchronize(device)
        end = time.perf_counter()

        if measure_latency:
            latency_time += end - start
            latency_images += images.size(0)

        loss = F.cross_entropy(logits, targets)
        acc1, acc5 = accuracy(logits, targets, topk=(1, 5))
        batch_size = images.size(0)
        loss_sum += float(loss) * batch_size
        top1_sum += float(acc1)
        top5_sum += float(acc5)
        sample_sum += batch_size

        if use_progress and args.print_freq > 0 and step % args.print_freq == 0:
            progress.set_postfix(
                loss=f"{float(loss):.4f}",
                top1=f"{100.0 * float(acc1) / batch_size:.2f}",
                top5=f"{100.0 * float(acc5) / batch_size:.2f}",
            )

    if use_progress:
        progress.close()

    reduced = reduce_tensor([loss_sum, top1_sum, top5_sum, sample_sum, latency_time, latency_images], device)
    loss_sum, top1_sum, top5_sum, sample_sum, latency_time, latency_images = reduced.tolist()
    return {
        "val_loss": loss_sum / max(1.0, sample_sum),
        "val_top1": 100.0 * top1_sum / max(1.0, sample_sum),
        "val_top5": 100.0 * top5_sum / max(1.0, sample_sum),
        "latency_ms_per_image": 1000.0 * latency_time / max(1.0, latency_images),
    }


def save_checkpoint(path: Path, state: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def export_eval_state_dict(model_without_ddp: nn.Module, ema_model) -> Dict[str, torch.Tensor]:
    if ema_model is not None:
        return ema_model.module.state_dict()
    return model_without_ddp.state_dict()


def print_model_summary(
    args,
    method: str,
    selected: List[str],
    selected_scores: List[Tuple[str, float]],
    mtl_replaced_convs: int,
    total_params: int,
    trainable_params: int,
    rank: int,
    world_size: int,
) -> None:
    if not is_main_process(rank):
        return
    global_batch = args.batch_size * world_size
    print(f"Method: {method}")
    print(f"K={args.K}, R={args.R}, T={args.T}, tau={args.tau}, skip_1x1={args.skip_1x1}")
    print(f"World size: {world_size}, batch size per process: {args.batch_size}, global batch size: {global_batch}")
    if method in ("dmtl", "rkmtl"):
        print(f"MTL convs replaced: {mtl_replaced_convs}")
    if method == "rkmtl":
        print(f"Rk-MTL selection checkpoint: {args.selection_checkpoint}")
        print(f"Rk-MTL below tau: {getattr(args, 'rkmtl_below_threshold', len(selected))}; skipped by scope: {getattr(args, 'rkmtl_skipped_below_threshold', 0)}")
    if selected:
        print(f"Replaced {len(selected)} layers:")
        score_map = dict(selected_scores)
        for name in selected:
            if name in score_map:
                print(f"  {name} (normalized_effective_rank={score_map[name]:.6f})")
            else:
                print(f"  {name}")
    print(f"Model params: total={total_params:,}, trainable={trainable_params:,} ({trainable_params / 1e6:.3f}M)")


def main() -> None:
    args = parse_args()
    method = infer_method(args)
    validate_method_args(args, method)

    distributed, rank, world_size, local_rank, device = setup_distributed()
    args.world_size = world_size
    args.rank = rank
    args.local_rank = local_rank

    torch.backends.cudnn.benchmark = True
    set_seed(args.seed, rank)

    exp_dir = Path(args.output_dir) / args.exp_name
    checkpoints_dir = exp_dir / "checkpoints"
    if is_main_process(rank):
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

    model, selected, selected_scores = build_model(args, method)
    model = model.to(device)
    initialize_dynamic_layers(model, device, args.train_crop_size)
    mtl_replaced_convs = count_mtl_replaced_convs(model)
    total_params, trainable_params = count_parameters(model)
    print_model_summary(args, method, selected, selected_scores, mtl_replaced_convs, total_params, trainable_params, rank, world_size)

    if args.dry_run:
        cleanup_distributed(distributed)
        return

    train_loader, val_loader, train_sampler = build_dataloaders(args, distributed, rank, world_size)
    steps_per_epoch = args.max_train_steps if args.max_train_steps > 0 else len(train_loader)
    effective_lr = compute_effective_lr(args, world_size)

    if is_main_process(rank):
        print(f"Training on: {args.data_dir}")
        print(f"Effective LR: {effective_lr:.6f}")
        print(f"Checkpoints will be saved to: {checkpoints_dir.resolve()}")

    profile_metrics = profile_model(model, device, args.val_crop_size)
    model_without_ddp = model
    if distributed:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)
        model_without_ddp = model.module

    optimizer = SGD(build_param_groups(model_without_ddp, args), lr=effective_lr, momentum=args.momentum)
    scheduler = build_scheduler(optimizer, steps_per_epoch, args)
    ema_model = build_ema_model(model_without_ddp, device, args)

    run = None
    if is_main_process(rank):
        if wandb is None:
            print("W&B is not installed; logging disabled.")
        else:
            wandb_mode = "disabled" if args.no_wandb else "online"
            run = wandb.init(project=args.wandb_project, name=args.exp_name, config=vars(args), mode=wandb_mode)

    best_top1 = -1.0
    best_epoch = -1

    for epoch in range(args.epochs):
        epoch_start = time.time()
        train_metrics = train_one_epoch(
            model=model,
            model_without_ddp=model_without_ddp,
            ema_model=ema_model,
            optimizer=optimizer,
            scheduler=scheduler,
            loader=train_loader,
            sampler=train_sampler,
            device=device,
            args=args,
            epoch=epoch,
        )

        eval_model = ema_model if ema_model is not None else model_without_ddp
        eval_metrics = evaluate(eval_model, val_loader, device, args)
        epoch_time = time.time() - epoch_start
        total_params, trainable_params = count_parameters(model_without_ddp)
        runtime_gflops = compute_runtime_gflops(profile_metrics["gmacs"], eval_metrics["latency_ms_per_image"])

        log_data = {
            "epoch": epoch + 1,
            "train/loss": train_metrics["train_loss"],
            "train/lr": train_metrics["lr"],
            "val/loss": eval_metrics["val_loss"],
            "val/top1": eval_metrics["val_top1"],
            "val/top5": eval_metrics["val_top5"],
            "val/latency_ms_per_image": eval_metrics["latency_ms_per_image"],
            "model/total_params": total_params,
            "model/trainable_params": trainable_params,
            "model/gmacs": profile_metrics["gmacs"],
            "model/gflops": runtime_gflops,
            "time/epoch_seconds": epoch_time,
        }

        if is_main_process(rank):
            print(
                f"Epoch {epoch + 1}/{args.epochs} - "
                f"train_loss={train_metrics['train_loss']:.4f} "
                f"val_top1={eval_metrics['val_top1']:.2f} "
                f"val_top5={eval_metrics['val_top5']:.2f} "
                f"params={trainable_params:,} "
                f"GFLOPs={runtime_gflops:.2f} "
                f"GMACs={profile_metrics['gmacs']:.2f} "
                f"latency={eval_metrics['latency_ms_per_image']:.3f} ms/img"
            )

            if run is not None:
                wandb.log(log_data)

            checkpoint = {
                "epoch": epoch + 1,
                "args": vars(args),
                "method": method,
                "selected_layers": selected,
                "selected_scores": selected_scores,
                "model_state": model_without_ddp.state_dict(),
                "ema_state": ema_model.state_dict() if ema_model is not None else None,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_top1": best_top1,
            }
            save_checkpoint(checkpoints_dir / "last.pth", checkpoint)
            save_checkpoint(
                checkpoints_dir / "last_weights.pth",
                {"state_dict": export_eval_state_dict(model_without_ddp, ema_model), "epoch": epoch + 1, "top1": eval_metrics["val_top1"]},
            )

            if eval_metrics["val_top1"] > best_top1:
                best_top1 = eval_metrics["val_top1"]
                best_epoch = epoch + 1
                checkpoint["best_top1"] = best_top1
                best_checkpoint_path = checkpoints_dir / "best.pth"
                best_weights_path = checkpoints_dir / "best_weights.pth"
                save_checkpoint(best_checkpoint_path, checkpoint)
                save_checkpoint(
                    best_weights_path,
                    {"state_dict": export_eval_state_dict(model_without_ddp, ema_model), "epoch": epoch + 1, "top1": eval_metrics["val_top1"]},
                )
                print(f"Saved new best checkpoint at epoch {epoch + 1} with top1={best_top1:.2f}")
                print(f"  best checkpoint: {best_checkpoint_path.resolve()}")
                print(f"  best weights: {best_weights_path.resolve()}")

    if is_main_process(rank):
        print(f"Training finished. Best top1={best_top1:.2f} at epoch {best_epoch}")
        if run is not None:
            run.finish()

    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
