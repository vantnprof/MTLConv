from collections import OrderedDict
from typing import Callable, List, Sequence, Tuple

import torch


MetricFn = Callable[[torch.Tensor], float]


def extract_state_dict(ckpt_obj: object) -> OrderedDict:
    if isinstance(ckpt_obj, OrderedDict):
        return ckpt_obj
    if isinstance(ckpt_obj, dict):
        for key in ("state_dict", "model_state_dict", "model_state", "net"):
            if key in ckpt_obj and isinstance(ckpt_obj[key], (dict, OrderedDict)):
                return OrderedDict(ckpt_obj[key])
        for key in ("ema", "model"):
            if key in ckpt_obj:
                inner = ckpt_obj[key]
                if hasattr(inner, "state_dict"):
                    return OrderedDict(inner.state_dict())
                if isinstance(inner, (dict, OrderedDict)):
                    return OrderedDict(inner)
        if ckpt_obj and all(isinstance(v, torch.Tensor) for v in ckpt_obj.values()):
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


def compute_matrix_rank_tolerance(
    singular_values: torch.Tensor,
    matrix_rows: int,
    matrix_cols: int,
) -> float:
    if singular_values.numel() == 0:
        return 0.0
    smax = float(singular_values.max().item())
    eps = torch.finfo(singular_values.dtype).eps
    return smax * float(max(matrix_rows, matrix_cols)) * float(eps)


def compute_matrix_rank_from_singular_values(
    singular_values: torch.Tensor,
    matrix_rows: int,
    matrix_cols: int,
) -> int:
    if singular_values.numel() == 0:
        return 0
    tol = compute_matrix_rank_tolerance(singular_values, matrix_rows, matrix_cols)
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


def compute_normalized_effective_rank(weight: torch.Tensor) -> float:
    matrix = weight.detach().to(dtype=torch.float32, device="cpu").reshape(weight.shape[0], -1)
    matrix_rows = int(matrix.shape[0])
    matrix_cols = int(matrix.shape[1])
    m = min(matrix_rows, matrix_cols)
    if m == 0:
        return 0.0

    singular_values = torch.linalg.svdvals(matrix)
    singular_sum = float(singular_values.sum().item())
    if singular_sum <= 0.0:
        return 0.0

    p = singular_values / singular_sum
    p = p[p > 0]
    entropy = float(-(p * torch.log(p)).sum().item())
    effective_rank = torch.exp(torch.tensor(entropy, dtype=torch.float32)).item()
    return float(effective_rank) / float(m)


def select_checkpoint_conv_layers_by_metric(
    checkpoint_path: str,
    eligible_module_names: Sequence[str],
    threshold: float,
    metric_fn: MetricFn,
    skip_1x1: bool = False,
    weight_key_suffix: str = ".weight",
) -> Tuple[List[str], List[Tuple[str, float]], int, int]:
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("Threshold must be in [0, 1].")

    state_dict = load_state_dict_from_checkpoint(checkpoint_path)
    eligible = set(eligible_module_names)
    conv_metric_rows: List[Tuple[str, float]] = []

    for name, tensor in state_dict.items():
        if not (name.endswith(weight_key_suffix) and isinstance(tensor, torch.Tensor) and tensor.ndim == 4):
            continue
        if skip_1x1 and tuple(int(x) for x in tensor.shape[-2:]) == (1, 1):
            continue
        module_name = name.removesuffix(weight_key_suffix)
        conv_metric_rows.append((module_name, metric_fn(tensor)))

    below_threshold = [(name, value) for name, value in conv_metric_rows if value < threshold]
    selected = [(name, value) for name, value in below_threshold if name in eligible]
    not_replaceable_count = len(below_threshold) - len(selected)
    selected_names = [name for name, _ in selected]
    return selected_names, selected, len(below_threshold), not_replaceable_count
