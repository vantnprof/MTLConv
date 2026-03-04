import argparse
import math
import os
import random
import time
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from src.lowrank import do_cnn2lowrank
from src.mlconv import do_cnn2mlconv
from src.mtl import do_cnn2mtl
from tqdm import tqdm
from utils.computation import calculate_model_multiplications


class LegacyMLConv(nn.Module):
    """
    Backward-compatible MLConv used by older checkpoints
    with pointwise_in/depthwise/pointwise_out weights.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        bias: bool = False,
        rank: int = 1,
    ) -> None:
        super().__init__()
        kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        stride = (stride, stride) if isinstance(stride, int) else stride
        padding = (padding, padding) if isinstance(padding, int) else padding
        self.pointwise_in = nn.Conv2d(in_channels, rank, kernel_size=1, stride=1, padding=0, bias=False)
        self.depthwise = nn.Conv2d(
            rank,
            rank,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=rank,
            bias=False,
        )
        self.pointwise_out = nn.Conv2d(rank, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pointwise_in(x)
        x = self.depthwise(x)
        x = self.pointwise_out(x)
        return x


def do_cnn2mlconv_legacy(model: nn.Module, rank: int) -> nn.Module:
    def replace_conv_with_legacy(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.Conv2d):
                setattr(
                    module,
                    name,
                    LegacyMLConv(
                        in_channels=child.in_channels,
                        out_channels=child.out_channels,
                        kernel_size=child.kernel_size,
                        stride=child.stride,
                        padding=child.padding,
                        bias=child.bias is not None,
                        rank=rank,
                    ),
                )
            else:
                replace_conv_with_legacy(child)

    replace_conv_with_legacy(model)
    return model


def extract_state_dict(ckpt_obj: object) -> OrderedDict:
    if isinstance(ckpt_obj, OrderedDict):
        return ckpt_obj
    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            if key in ckpt_obj:
                inner = ckpt_obj[key]
                if isinstance(inner, OrderedDict):
                    return inner
                if isinstance(inner, dict):
                    return OrderedDict(inner)
    raise ValueError("Unsupported checkpoint format: expected a state_dict or a dict containing one.")


def strip_module_prefix(state_dict: OrderedDict) -> OrderedDict:
    if not state_dict:
        return state_dict
    if not all(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return OrderedDict((k[len("module."):], v) for k, v in state_dict.items())


def detect_method_from_state_dict(state_dict: OrderedDict) -> str:
    keys = state_dict.keys()
    if any(k.endswith(".U1") for k in keys):
        return "mtl"
    if any(".vertical_conv.weight" in k for k in keys):
        return "lowrank"
    if any(".pointwise_in.weight" in k for k in keys):
        return "mlconv"
    if any(k.endswith(".W1") for k in keys):
        return "mlconv"
    return "vanilla"


def detect_mtl_replaces(state_dict: OrderedDict) -> List[str]:
    return sorted({k[: -len(".U1")] for k in state_dict.keys() if k.endswith(".U1")})


def detect_mlconv_format_from_state_dict(state_dict: OrderedDict) -> Optional[str]:
    keys = state_dict.keys()
    if any(".pointwise_in.weight" in k for k in keys):
        return "legacy_separable"
    if any(k.endswith(".W1") for k in keys):
        return "tensorized"
    return None


def divisors(n: int) -> List[int]:
    if n <= 0:
        return []
    out = set()
    for i in range(1, int(math.sqrt(n)) + 1):
        if n % i == 0:
            out.add(i)
            out.add(n // i)
    return sorted(out)


def infer_lowrank_rank(state_dict: OrderedDict) -> Optional[int]:
    ranks = {int(v.shape[0]) for k, v in state_dict.items() if ".vertical_conv.weight" in k}
    if len(ranks) == 1:
        return next(iter(ranks))
    return None


def infer_mlconv_rank_candidates(state_dict: OrderedDict) -> List[int]:
    legacy_dims = [int(v.shape[1]) for k, v in state_dict.items() if k.endswith(".pointwise_out.weight")]
    if legacy_dims:
        return sorted(set(legacy_dims))

    dims = [int(v.shape[0]) for k, v in state_dict.items() if k.endswith(".W1")]
    if not dims:
        return []
    g = dims[0]
    for d in dims[1:]:
        g = math.gcd(g, d)
    # Try smaller ranks first.
    return divisors(g)


def build_model(
    arch: str,
    num_classes: int,
    method: str,
    rank: Optional[int],
    replaces: Optional[List[str]],
    mlconv_format: Optional[str] = None,
) -> nn.Module:
    model = getattr(models, arch)(num_classes=num_classes)
    if method == "lowrank":
        if rank is None:
            raise ValueError("Rank is required for lowrank.")
        model = do_cnn2lowrank(model=model, rank=rank)
    elif method == "mlconv":
        if rank is None:
            raise ValueError("Rank is required for mlconv.")
        if mlconv_format == "legacy_separable":
            model = do_cnn2mlconv_legacy(model=model, rank=rank)
        else:
            model = do_cnn2mlconv(model=model, rank=rank)
    elif method == "mtl":
        if not replaces:
            raise ValueError("`replaces` is required for MTL.")
        model = do_cnn2mtl(model=model, replaces=replaces)
    elif method != "vanilla":
        raise ValueError(f"Unsupported method: {method}")
    return model


def load_checkpoint_into_model(
    arch: str,
    num_classes: int,
    method: str,
    state_dict: OrderedDict,
    rank: Optional[int],
    replaces: Optional[List[str]],
    image_size: int,
    mlconv_format: Optional[str],
) -> Tuple[nn.Module, Optional[int], Optional[List[str]], Optional[str]]:
    # Resolve MTL replace list automatically if not provided.
    if method == "mtl" and (not replaces):
        replaces = detect_mtl_replaces(state_dict)
        if not replaces:
            raise ValueError("Could not infer `replaces` for MTL from checkpoint.")

    # Rank inference for lowrank.
    if method == "lowrank" and rank is None:
        rank = infer_lowrank_rank(state_dict)
        if rank is None:
            raise ValueError("Could not infer lowrank rank from checkpoint. Please pass --rank.")

    # Rank inference for mlconv by trying candidates.
    if method == "mlconv":
        inferred_mlconv_format = detect_mlconv_format_from_state_dict(state_dict)
        if mlconv_format is None:
            mlconv_format = inferred_mlconv_format or "tensorized"

    if method == "mlconv" and rank is None:
        candidates = infer_mlconv_rank_candidates(state_dict)
        if not candidates:
            raise ValueError("Could not infer MLConv rank from checkpoint. Please pass --rank.")
        last_err = None
        for candidate in candidates:
            try:
                model = build_model(
                    arch,
                    num_classes,
                    method,
                    candidate,
                    replaces,
                    mlconv_format=mlconv_format,
                )
                model.load_state_dict(state_dict, strict=True)
                return model, candidate, replaces, mlconv_format
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise ValueError(
            f"Failed to infer MLConv rank from candidates {candidates}. "
            f"Last error: {last_err}"
        )

    model = build_model(arch, num_classes, method, rank, replaces, mlconv_format=mlconv_format)
    if method == "mtl":
        # MTL lazily initializes U1/U2 on first forward pass.
        model.eval()
        with torch.no_grad():
            _ = model(torch.zeros(2, 3, image_size, image_size))
    model.load_state_dict(state_dict, strict=True)
    return model, rank, replaces, mlconv_format


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    total = 0
    correct = 0
    for images, labels in tqdm(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss_sum += float(loss.item()) * images.size(0)
        preds = logits.argmax(dim=1)
        total += labels.size(0)
        correct += int((preds == labels).sum().item())
    avg_loss = loss_sum / max(total, 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc


def build_cifar10_loaders(data_root: str, batch_size: int, num_workers: int, download: bool) -> Tuple[DataLoader, DataLoader]:
    # Match train_resnet.py transforms exactly.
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
    train_set = datasets.CIFAR10(root=data_root, train=True, download=download, transform=transform_train)
    test_set = datasets.CIFAR10(root=data_root, train=False, download=download, transform=transform_test)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def benchmark_forward_pass(
    model: nn.Module,
    device: torch.device,
    image_size: int,
    num_runs: int,
    warmup_runs: int,
    batch_size: int,
) -> Dict[str, float]:
    if num_runs <= 0:
        raise ValueError("--time_num_runs must be > 0")
    if warmup_runs < 0:
        raise ValueError("--time_warmup_runs must be >= 0")
    if batch_size <= 0:
        raise ValueError("--time_batch_size must be > 0")

    model.eval()
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=device)
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.synchronize()
    for _ in range(warmup_runs):
        _ = model(dummy)
    if is_cuda:
        torch.cuda.synchronize()

    timings_ms: List[float] = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = model(dummy)
        if is_cuda:
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - start) * 1000.0)

    arr = np.array(timings_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "median_ms": float(np.median(arr)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "batch_size": float(batch_size),
        "per_image_ms": float(arr.mean() / batch_size),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-10 classification checkpoints.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint (state_dict).")
    parser.add_argument("--arch", type=str, default="resnet101", help="Torchvision model arch, e.g. resnet18/resnet50/resnet101.")
    parser.add_argument(
        "--method",
        type=str,
        default="auto",
        choices=["auto", "vanilla", "lowrank", "mlconv", "mtl"],
        help="Model variant. Use auto to infer from checkpoint keys.",
    )
    parser.add_argument("--rank", type=int, default=None, help="Rank for lowrank/mlconv (auto-inferred when possible).")
    parser.add_argument("--replaces", nargs="+", default=None, help="MTL replace modules. Auto-inferred from checkpoint if omitted.")
    parser.add_argument(
        "--mlconv_format",
        type=str,
        default="auto",
        choices=["auto", "tensorized", "legacy_separable"],
        help="MLconv checkpoint format. Use auto to infer from checkpoint keys.",
    )
    parser.add_argument("--num_classes", type=int, default=10, help="Number of classes.")
    parser.add_argument("--data_root", type=str, default="./data", help="Dataset root.")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for evaluation.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if missing.")
    parser.add_argument("--image_size", type=int, default=32, help="Input image size for MTL lazy init.")
    parser.add_argument("--seed", type=int, default=2505, help="Random seed (for deterministic train-time augmentation sampling).")
    parser.add_argument("--time_num_runs", type=int, default=100, help="Number of timed forward passes.")
    parser.add_argument("--time_warmup_runs", type=int, default=20, help="Number of warmup forward passes.")
    parser.add_argument("--time_batch_size", type=int, default=1, help="Batch size used for forward-pass timing.")
    parser.add_argument("--skip_timing", action="store_true", help="Skip forward-pass timing.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ckpt_obj = torch.load(args.checkpoint, map_location="cpu")
    state_dict = strip_module_prefix(extract_state_dict(ckpt_obj))

    method = args.method if args.method != "auto" else detect_method_from_state_dict(state_dict)
    replaces = args.replaces
    rank = args.rank
    mlconv_format = None if args.mlconv_format == "auto" else args.mlconv_format

    model, resolved_rank, resolved_replaces, resolved_mlconv_format = load_checkpoint_into_model(
        arch=args.arch,
        num_classes=args.num_classes,
        method=method,
        state_dict=state_dict,
        rank=rank,
        replaces=replaces,
        image_size=args.image_size,
        mlconv_format=mlconv_format,
    )
    theoretical_multiplications = calculate_model_multiplications(
        model=model,
        input_shape=(1, 3, args.image_size, args.image_size),
    )
    model.to(device)
    total_params, trainable_params = count_parameters(model)
    timing = None
    if not args.skip_timing:
        timing = benchmark_forward_pass(
            model=model,
            device=device,
            image_size=args.image_size,
            num_runs=args.time_num_runs,
            warmup_runs=args.time_warmup_runs,
            batch_size=args.time_batch_size,
        )

    train_loader, test_loader = build_cifar10_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
    )

    train_loss, train_acc = evaluate(model, train_loader, device)
    test_loss, test_acc = evaluate(model, test_loader, device)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: {args.arch}")
    print(f"Resolved method: {method}")
    if resolved_rank is not None:
        print(f"Resolved rank: {resolved_rank}")
    if resolved_mlconv_format is not None:
        print(f"Resolved MLconv format: {resolved_mlconv_format}")
    if resolved_replaces:
        print(f"Resolved replaces ({len(resolved_replaces)}): {resolved_replaces}")
    print(f"Parameters: total={total_params:,} | trainable={trainable_params:,}")
    print(
        "Theoretical multiplications (forward, batch=1): "
        f"{theoretical_multiplications:,.0f}"
    )
    if timing is not None:
        print(
            "Forward pass timing: "
            f"mean={timing['mean_ms']:.3f} ms | "
            f"std={timing['std_ms']:.3f} ms | "
            f"median={timing['median_ms']:.3f} ms | "
            f"min={timing['min_ms']:.3f} ms | "
            f"max={timing['max_ms']:.3f} ms | "
            f"batch_size={int(timing['batch_size'])} | "
            f"per_image={timing['per_image_ms']:.3f} ms"
        )
    print(f"Train loss: {train_loss:.4f} | Train accuracy: {train_acc:.2f}%")
    print(f"Test  loss: {test_loss:.4f} | Test  accuracy: {test_acc:.2f}%")


if __name__ == "__main__":
    main()
