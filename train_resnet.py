#import ssl
#ssl._create_default_https_context = ssl._create_unverified_context

import argparse
import torch
from torchvision import datasets, transforms
import torch.nn as nn
import torch.optim as optim
import os
import time
import wandb
import random
from collections import OrderedDict
from typing import List, Optional, Tuple
from src.lowrank import do_cnn2lowrank
from src.mlconv import do_cnn2mlconv
from src.mtl import do_cnn2mtl
from tqdm import tqdm
from torchvision import models
import numpy as np
from utils.computation import calculate_model_multiplications, measure_cpu_inference_time


def extract_state_dict(ckpt_obj: object) -> OrderedDict:
    if isinstance(ckpt_obj, OrderedDict):
        return ckpt_obj
    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "model_state_dict", "net"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], (dict, OrderedDict)):
                return OrderedDict(ckpt_obj[key])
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


def load_state_dict_from_checkpoint(checkpoint_path: str) -> OrderedDict:
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
    return strip_module_prefix(extract_state_dict(ckpt))


def compute_matrix_rank_from_singular_values(
    singular_values: torch.Tensor,
    matrix_rows: int,
    matrix_cols: int,
) -> int:
    if singular_values.numel() == 0:
        return 0
    smax = float(singular_values.max().item())
    eps = torch.finfo(singular_values.dtype).eps
    tol = smax * float(max(matrix_rows, matrix_cols)) * float(eps)
    return int((singular_values > tol).sum().item())


def compute_rank_over_min_dim(weight: torch.Tensor) -> float:
    matrix = weight.detach().to(dtype=torch.float32, device="cpu").reshape(weight.shape[0], -1)
    matrix_rows = int(matrix.shape[0])
    matrix_cols = int(matrix.shape[1])
    m = min(matrix_rows, matrix_cols)
    if m == 0:
        return 0.0
    singular_values = torch.linalg.svdvals(matrix)
    matrix_rank = compute_matrix_rank_from_singular_values(singular_values, matrix_rows, matrix_cols)
    return float(matrix_rank) / float(m)


def get_replacement_mode(model_name_lower: str) -> Optional[str]:
    if "mtl" in model_name_lower:
        return "mtl"
    if "mlconv" in model_name_lower:
        return "mlconv"
    if "lowrank" in model_name_lower:
        return "lowrank"
    return None


def is_replaceable_conv_for_mode(
    module: nn.Module,
    replacement_mode: str,
    skip_1x1_replacement: bool = False,
) -> bool:
    if not isinstance(module, nn.Conv2d):
        return False
    if skip_1x1_replacement and module.kernel_size == (1, 1):
        return False
    return True


def merge_unique_keep_order(first: List[str], second: List[str]) -> List[str]:
    merged: List[str] = []
    seen = set()
    for item in first + second:
        if item in seen:
            continue
        seen.add(item)
        merged.append(item)
    return merged


def select_replacements_by_rank_over_min_dim(
    model: nn.Module,
    checkpoint_path: str,
    threshold: float,
    replacement_mode: str,
    skip_1x1_replacement: bool = False,
) -> Tuple[List[str], List[Tuple[str, float]], int, int]:
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("--rank_over_min_dim_threshold must be in [0, 1].")

    state_dict = load_state_dict_from_checkpoint(checkpoint_path)
    conv_rank_rows: List[Tuple[str, float]] = []
    for name, tensor in state_dict.items():
        if name.endswith(".weight") and isinstance(tensor, torch.Tensor) and tensor.ndim == 4:
            module_name = name.removesuffix(".weight")
            rank_over_min_dim = compute_rank_over_min_dim(tensor)
            conv_rank_rows.append((module_name, rank_over_min_dim))

    eligible_module_names = {
        module_name
        for module_name, module in model.named_modules()
        if is_replaceable_conv_for_mode(
            module,
            replacement_mode,
            skip_1x1_replacement=skip_1x1_replacement,
        )
    }

    below_threshold = [(name, value) for name, value in conv_rank_rows if value < threshold]
    selected = [(name, value) for name, value in below_threshold if name in eligible_module_names]
    not_replaceable_count = len(below_threshold) - len(selected)
    selected_names = [name for name, _ in selected]
    return selected_names, selected, len(below_threshold), not_replaceable_count


def unwrap_model(model: nn.Module) -> nn.Module:
    if isinstance(model, nn.DataParallel):
        return model.module
    return model


def train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    requested_gpu_ids = args.gpu_ids if args.gpu_ids is not None else []
    using_data_parallel = False
    if requested_gpu_ids:
        if not torch.cuda.is_available():
            raise ValueError("--gpu_ids was provided but CUDA is not available.")
        device_count = torch.cuda.device_count()
        invalid_gpu_ids = [gpu_id for gpu_id in requested_gpu_ids if gpu_id < 0 or gpu_id >= device_count]
        if invalid_gpu_ids:
            raise ValueError(
                f"Invalid --gpu_ids {invalid_gpu_ids}. Available CUDA devices: 0..{device_count - 1}"
            )
        args.device = torch.device(f"cuda:{requested_gpu_ids[0]}")
        using_data_parallel = len(requested_gpu_ids) > 1
    else:
        args.device = torch.device(args.device)

    if args.device.type == "cuda":
        if using_data_parallel:
            gpu_names = [torch.cuda.get_device_name(gpu_id) for gpu_id in requested_gpu_ids]
            print(f"Using DataParallel on GPUs {requested_gpu_ids}: {gpu_names}")
            args.device_configuration = [torch.cuda.get_device_properties(gpu_id) for gpu_id in requested_gpu_ids]
        else:
            device_index = 0 if args.device.index is None else int(args.device.index)
            print("Using device:", torch.cuda.get_device_name(device_index))
            args.device_configuration = torch.cuda.get_device_properties(device_index)
    else:
        print("Using device: CPU")
        args.device_configuration = "CPU"
    torch.set_float32_matmul_precision('high')

    os.makedirs(os.path.join(args.output_dir, args.exp_name), exist_ok=True)
    args.saving_path = os.path.join(args.output_dir, args.exp_name + "_model.pth")
    args.best_path = os.path.join(args.output_dir, 'best_' + args.exp_name+"_model.pth")
    run = wandb.init(project=args.wandb_project, name=args.exp_name, config=args)

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # Data transforms
    if 'cifar' in args.data:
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
    elif 'imagenet' in args.data:
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    if args.data == "cifar10":
        train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
        val_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    elif args.data == "imagenet":
        train_dataset = datasets.ImageNet(root="./data", split='train', transform=transform)
        val_dataset = datasets.ImageNet(root="./data", split="val", transform=transform)

    indices = np.random.choice(len(train_dataset), int(args.fraction * len(train_dataset)), replace=False)
    train_dataset = torch.utils.data.Subset(train_dataset, indices)
    
    # Data loaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch, 
                                               shuffle=True, num_workers=args.num_workers)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch, 
                                             shuffle=False, num_workers=args.num_workers)
    original_model_name = args.model.split("_")[-1]
    model = getattr(models, original_model_name)(num_classes=args.num_classes)

    model_name_lower = args.model.lower()
    if "mtl" in model_name_lower and "lowrank" in model_name_lower:
        raise ValueError(
            "Hybrid low-rank + MTL is not supported. "
            "Use one of: vanilla CNN, low-rank CNN, MLConv, or MTL."
        )
    if "mtl" in model_name_lower and "mlconv" in model_name_lower:
        raise ValueError(
            "Hybrid mlconv+mtl is not supported. "
            "Use one of: vanilla CNN, low-rank CNN, MLConv, or MTL."
        )

    replacement_mode = get_replacement_mode(model_name_lower)
    if args.rank_over_min_dim_checkpoint and args.rank_over_min_dim_threshold is None:
        raise ValueError("Provide --rank_over_min_dim_threshold together with --rank_over_min_dim_checkpoint.")
    if args.rank_over_min_dim_threshold is not None and args.rank_over_min_dim_checkpoint is None:
        raise ValueError("Provide --rank_over_min_dim_checkpoint when using --rank_over_min_dim_threshold.")
    if args.rank_over_min_dim_threshold is not None and replacement_mode is None:
        raise ValueError(
            "--rank_over_min_dim_threshold is only supported for MTL/LowRank/MLConv models "
            "(use --model mtl_*/lowrank_*/mlconv_*)."
        )

    if args.rank_over_min_dim_threshold is not None and replacement_mode is not None:
        auto_replaces, auto_rows, below_count, not_replaceable_count = select_replacements_by_rank_over_min_dim(
            model=model,
            checkpoint_path=args.rank_over_min_dim_checkpoint,
            threshold=args.rank_over_min_dim_threshold,
            replacement_mode=replacement_mode,
            skip_1x1_replacement=args.skip_1x1_replacement,
        )
        args.replaces = merge_unique_keep_order(args.replaces, auto_replaces)
        print(
            f"Auto-select from checkpoint '{args.rank_over_min_dim_checkpoint}': "
            f"{below_count} conv layer(s) below threshold {args.rank_over_min_dim_threshold}."
        )
        if not_replaceable_count > 0:
            print(
                f"Skipped {not_replaceable_count} layer(s) below threshold because they are not "
                f"replaceable by {replacement_mode}."
            )
        print(f"Auto-selected replaceable layers: {len(auto_rows)}")
        for layer_name, value in auto_rows:
            print(f"  - {layer_name} (rank/min-dim={value:.6f})")

    print("Modules will be replaced: ", args.replaces)

    if "mtl" in model_name_lower:
        model = do_cnn2mtl(
            model=model,
            replaces=args.replaces,
            skip_1x1_replacement=args.skip_1x1_replacement,
        )
    elif "mlconv" in model_name_lower:
        mlconv_replaces: Optional[List[str]]
        if args.replaces:
            mlconv_replaces = args.replaces
        elif args.rank_over_min_dim_threshold is not None:
            mlconv_replaces = []
        else:
            mlconv_replaces = None
        model = do_cnn2mlconv(
            model=model,
            rank=args.rank,
            replaces=mlconv_replaces,
            skip_1x1_replacement=args.skip_1x1_replacement,
        )
    elif "lowrank" in model_name_lower:
        lowrank_replaces: Optional[List[str]]
        if args.replaces:
            lowrank_replaces = args.replaces
        elif args.rank_over_min_dim_threshold is not None:
            lowrank_replaces = []
        else:
            lowrank_replaces = None
        model = do_cnn2lowrank(
            model=model,
            rank=args.rank,
            replaces=lowrank_replaces,
            skip_1x1_replacement=args.skip_1x1_replacement,
        )

    total_computation = calculate_model_multiplications(model, input_shape=(1, 3, 32, 32))
    print("Total computation in theory: ", total_computation)

    # Measure CPU inference time
    timing_results = measure_cpu_inference_time(
        model=model,
        input_shape=(1, 3, 32, 32),
        num_runs=100,
        warmup_runs=20
    )
    print(f"Average: {timing_results['mean_ms']:.3f} ms")
    #exit(0)
    
    num_cnn_layers = sum(1 for _, module in model.named_modules() if isinstance(module, nn.Conv2d))
    print(f"Number of CNN layers in the model: {num_cnn_layers}")
    
    model.to(args.device)
    if using_data_parallel:
        model = nn.DataParallel(model, device_ids=requested_gpu_ids, output_device=requested_gpu_ids[0])
        print(f"DataParallel enabled with device_ids={requested_gpu_ids}")

    wandb.watch(model, log="all", log_freq=1, log_graph=True)

    # compute number of trainable parameters
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {model_params:,}")

    # wandb.log({"num_params": model_params})

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    # Training loop
    best_val_loss = float('inf')
    best_val_accuracy = 0.0
    best_model_params = model_params
    patience = int(1e2)  # You can make this an argument if you want
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        start_time = time.time()
        model.train()
        train_loss_accum = 0.0
        train_correct = 0
        train_total = 0
        ce_loss_mean = 0.0
        for images, labels in tqdm(train_loader):
            images, labels = images.to(args.device), labels.to(args.device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            ce_loss_mean += loss.item()

            loss.backward()
            optimizer.step()
            train_loss_accum += loss.item() * images.size(0)

            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        ce_loss_mean /= len(train_loader)

        epoch_duration = time.time() - start_time
        avg_train_loss = train_loss_accum / len(train_loader.dataset)
        train_accuracy = 100 * train_correct / train_total

        model.eval()
        val_loss_accum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader):
                images, labels = images.to(args.device), labels.to(args.device)
                outputs = model(images)
                loss = criterion(outputs, labels) 
                val_loss_accum += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_accuracy = 100 * val_correct / val_total
        val_loss = val_loss_accum / len(val_loader.dataset)

        model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model's parameters count: {model_params}")

        # Early stopping
        if val_accuracy > best_val_accuracy:
            epochs_no_improve = 0
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_model_params = model_params
            torch.save(unwrap_model(model).state_dict(), args.best_path)
            print(f"New best model saved to {args.best_path} - val_loss: {best_val_loss} - val_acc: {best_val_accuracy} - model_params: {best_model_params}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement in {patience} epochs)")
                break

        wandb.log({
            "epoch": epoch + 1,
            "ce_loss": ce_loss_mean,
            "train_loss": avg_train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "training_time": epoch_duration,
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_val_accuracy,
            "best_model_params": best_model_params,
            "model_params": model_params,
        })

        print(f"Epoch {epoch + 1}/{args.epochs} - "
              f"Train Loss: {avg_train_loss:.4f} - "
              f"Train Acc: {train_accuracy:.2f}% - "
              f"Val Loss: {val_loss:.4f} - "
              f"Val Acc: {val_accuracy:.2f}% - "
              f"Time: {epoch_duration:.2f}s"
              f"Best Val Loss: {best_val_loss:.4f} - "
              f"Best Val Acc: {best_val_accuracy:.2f}%"
              f"Best model params: {best_model_params}")
    
    final_model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Final model parameters: {final_model_params}")

    wandb.log({
        "final_model_params": final_model_params,
    })
    
    print("Training complete. \nBest validation loss:", best_val_loss)
    print("Best validation accuracy:", best_val_accuracy)    
    wandb.save(args.saving_path)
    torch.save(unwrap_model(model).state_dict(), args.saving_path)
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DNN model on Dataset")
    parser.add_argument("--model", type=str, default="resnet18", help="Model architecture")
    parser.add_argument("--num_classes", type=int, default=10, help="Number of classes for classification")
    parser.add_argument("--batch", type=int, default=128, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs for training")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate for optimizer")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="Weight decay for optimizer")
    parser.add_argument("--data", type=str, default="./data", help="Directory for dataset")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of dataset to use for training")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of workers for data loading")
    parser.add_argument("--device", type=str, default=torch.device("cuda") if torch.cuda.is_available() else "cpu", help="Device to use for training")
    parser.add_argument("--seed", type=int, default=2505, help="Random seed for reproducibility")
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save the model")
    parser.add_argument("--wandb_project", type=str, default="MultilinearTransformationLayer", help="WandB project name")
    parser.add_argument("--exp_name", type=str, default="Sanity check", help="Name of the experiment")
    parser.add_argument('--replaces', nargs='+', default=[], help='List of layer names will be replaced.', required=False)   
    parser.add_argument("--rank", type=int, default=1, help="Rank for low-rank CNN and MLConv")
    parser.add_argument(
        "--gpu_ids",
        nargs="+",
        type=int,
        default=None,
        help="CUDA GPU IDs for training. Use multiple IDs to enable DataParallel (e.g., --gpu_ids 0 1).",
    )
    parser.add_argument(
        "--rank_over_min_dim_threshold",
        type=float,
        default=None,
        help=(
            "Auto-select conv layers with rank/min-dim below this value. "
            "Requires --rank_over_min_dim_checkpoint."
        ),
    )
    parser.add_argument(
        "--rank_over_min_dim_checkpoint",
        type=str,
        default=None,
        help=(
            "Path to a trained vanilla checkpoint used to compute rank/min-dim "
            "for auto layer replacement."
        ),
    )
    parser.add_argument(
        "--skip_1x1_replacement",
        action="store_true",
        help="If set, 1x1 Conv2d layers are not replaced by MTL/MLConv/LowRank modules.",
    )
    # parser.add_argument("--lr_warmup_epochs", type=int, default=0, help="Epochs to warm up learning rate")
    args = parser.parse_args()

    train(args)
