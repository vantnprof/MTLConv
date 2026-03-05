import time
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn

from src.mlconv.mlconv import MLConv
from src.mtl.mtl import MTL

# Global variable to store the total multiplications.
total_multiplications = 0


# def count_multiplications_hook(module: nn.Module, input: tuple, output: Union[torch.Tensor, tuple]) -> None:
#     """
#     A forward hook that counts the number of multiplications in a layer.
#     This function is registered to run after a forward pass on a module.
#     """
#     global total_multiplications
    
#     # Get the input tensor
#     input_tensor = input[0]
    
#     # --- Linear Layers ---
#     if isinstance(module, nn.Linear):
#         # For a linear layer, multiplications = input_features * output_features
#         # input_tensor.shape is (batch_size, ..., in_features)
#         # module.out_features is the number of output features
#         in_features = module.in_features
#         out_features = module.out_features
#         # We consider the operations for a single item in the batch
#         multiplications = in_features * out_features
#         total_multiplications += multiplications
#         # print(f"Layer: {module.__class__.__name__}, Mults: {multiplications}")

#     # --- Convolutional Layers (2D) ---
#     elif isinstance(module, nn.Conv2d):
#         # For a conv layer, mults = Cin * Cout * K^2 * Hout * Wout
#         # input_tensor.shape is (batch_size, in_channels, in_height, in_width)
#         # output.shape is (batch_size, out_channels, out_height, out_width)
#         in_channels = module.in_channels
#         out_channels = module.out_channels
#         kernel_h, kernel_w = module.kernel_size
#         out_h, out_w = output.shape[2:] # from the output tensor shape
        
#         # Multiplications per output pixel = in_channels * kernel_h * kernel_w
#         # Total multiplications = (mults per output pixel) * (number of output pixels) * out_channels
#         multiplications = in_channels * out_channels * kernel_h * kernel_w * out_h * out_w
#         total_multiplications += multiplications
#         # print(f"Layer: {module.__class__.__name__}, Mults: {multiplications}")
def _as_tensor(output: Union[torch.Tensor, tuple, list]) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item
    raise TypeError(f"Unsupported output type for multiplication counting: {type(output)}")


def _count_linear_multiplications(module: nn.Linear, output: torch.Tensor) -> int:
    # Works for both [B, out] and [B, ..., out] linear outputs.
    batch = int(output.shape[0])
    if batch <= 0:
        return 0
    outputs_per_sample = int(output.numel() // batch)
    return int(outputs_per_sample * module.in_features)


def _count_conv2d_multiplications(module: nn.Conv2d, output: torch.Tensor) -> int:
    # Per output element, Conv2d performs:
    # (in_channels/groups) * kh * kw multiplications.
    batch = int(output.shape[0])
    if batch <= 0:
        return 0
    outputs_per_sample = int(output.numel() // batch)
    kh, kw = module.kernel_size
    mults_per_output = (module.in_channels // module.groups) * kh * kw
    return int(outputs_per_sample * mults_per_output)


def _count_mlconv_multiplications(module: MLConv, input_tensor: torch.Tensor, output_tensor: torch.Tensor) -> int:
    # For kernel_size == 1, MLConv falls back to self.impl (nn.Conv2d),
    # which is counted by the Conv2d hook.
    if not module.is_ml:
        return 0

    _, c_in, h_in, w_in = input_tensor.shape
    _, _, h_out, w_out = output_tensor.shape
    kh, kw = module.kernel_size
    c_or = module.out_channels * module.rank  # out_channels * rank

    # Forward path in src/mlconv/mlconv.py:
    # 1) x_proj = conv2d(x, W3, 1x1)
    # 2) x_proj = conv2d(x_proj, W1, khx1, groups=c_or)
    # 3) x_proj = conv2d(x_proj, W2, 1xkw, groups=c_or)
    mults_mode3 = c_or * h_in * w_in * c_in
    mults_mode1 = c_or * h_out * w_in * kh
    mults_mode2 = c_or * h_out * w_out * kw
    return int(mults_mode3 + mults_mode1 + mults_mode2)


def _count_mtl_multiplications(input_tensor: torch.Tensor, output_tensor: torch.Tensor) -> int:
    # Forward path in src/mtl/mtl.py:
    # 1) einsum('bchw,oc->bohw', X, U3)
    # 2) einsum('bchw,oh->bcow', out, U1)
    # 3) einsum('bchw,ow->bcho', out, U2)
    _, c_in, h_in, w_in = input_tensor.shape
    _, c_out, h_out, w_out = output_tensor.shape
    mults1 = c_out * h_in * w_in * c_in
    mults2 = c_out * w_in * h_out * h_in
    mults3 = c_out * h_out * w_out * w_in
    return int(mults1 + mults2 + mults3)


def count_multiplications_hook(module: nn.Module, input: tuple, output: Union[torch.Tensor, tuple, list]):
    """
    A forward hook that counts multiplications for standard and custom layers.
    - Handles nn.Linear and nn.Conv2d directly.
    - Adds custom calculations for MTL and tensorized MLConv.
    - LowRankConv2d is counted through its inner Conv2d layers.
    """
    global total_multiplications

    input_tensor = input[0]
    output_tensor = _as_tensor(output)

    if isinstance(module, nn.Linear):
        total_multiplications += _count_linear_multiplications(module, output_tensor)
    elif isinstance(module, nn.Conv2d):
        total_multiplications += _count_conv2d_multiplications(module, output_tensor)
    elif isinstance(module, MLConv):
        total_multiplications += _count_mlconv_multiplications(module, input_tensor, output_tensor)
    elif isinstance(module, MTL):
        total_multiplications += _count_mtl_multiplications(input_tensor, output_tensor)


def calculate_model_multiplications(model: nn.Module, input_shape: Union[List[int], Tuple[int, ...]]) -> int:
    """
    Calculates the total number of multiplications for a model's forward pass.

    Args:
        model (nn.Module): The PyTorch model.
        input_shape (Union[List[int], Tuple[int,...]]): The shape of the input tensor 
                                                        (including batch size, e.g., [1, 3, 224, 224]).

    Returns:
        int: The total number of theoretical multiplications.
    """
    global total_multiplications
    total_multiplications = 0  # Reset the global counter

    # Register forward hooks for operator types that perform multiplications.
    hooks = []
    for module in model.modules():
        # Do not hook LowRankConv2d directly because it is implemented as two
        # inner Conv2d modules and would be double-counted otherwise.
        if isinstance(module, (nn.Linear, nn.Conv2d, MTL, MLConv)):
            hook = module.register_forward_hook(count_multiplications_hook)
            hooks.append(hook)

    # Create a dummy input tensor on the model's current device/dtype.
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
    dummy_input = torch.randn(input_shape, device=device, dtype=dtype)

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(dummy_input)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)

    return int(total_multiplications)


def measure_cpu_inference_time(
    model: nn.Module, 
    input_shape: Tuple[int, ...], 
    num_runs: int = 100, 
    warmup_runs: int = 20
) -> Dict[str, float]:
    """
    Measures the average forward pass time of a PyTorch model on the CPU.

    Args:
        model (nn.Module): The PyTorch model to evaluate.
        input_shape (Tuple[int, ...]): The shape of the input tensor 
                                       (e.g., (1, 3, 224, 224)).
        num_runs (int): The number of timed forward passes to average.
        warmup_runs (int): The number of untimed forward passes to run for warm-up.

    Returns:
        Dict[str, float]: A dictionary containing the mean and standard deviation
                          of the inference time in milliseconds.
    """
    # 1. Prepare model and input
    device = torch.device("cpu")
    model.to(device)
    model.eval()  # Set the model to evaluation mode

    # Create a dummy input tensor
    dummy_input = torch.randn(input_shape, device=device)

    timings = []

    with torch.no_grad():
        # 2. Warm-up phase
        print(f"Running {warmup_runs} warm-up iterations...")
        for _ in range(warmup_runs):
            _ = model(dummy_input)

        # 3. Measurement phase
        print(f"Running {num_runs} timed iterations...")
        for _ in range(num_runs):
            # time.perf_counter() is suitable for measuring short durations
            start_time = time.perf_counter()
            _ = model(dummy_input)
            end_time = time.perf_counter()
            
            # Append time in milliseconds
            timings.append((end_time - start_time) * 1000)

    # 4. Calculate statistics
    timings_tensor = torch.tensor(timings)
    mean_ms = timings_tensor.mean().item()
    std_ms = timings_tensor.std().item()

    return {
        "mean_ms": mean_ms,
        "std_ms": std_ms,
        "num_runs": num_runs
    }
