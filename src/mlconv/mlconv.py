import torch
import torch.nn as nn
from typing import Tuple
from torch.nn import functional as F

    # class MLConv(nn.Module):
    #     def __init__(self, 
    #                  in_channels: int, 
    #                  out_channels: int, 
    #                  kernel_size: Tuple[int]=(3, 3),
    #                  stride: Tuple[int, int]=(1, 1),
    #                  padding: Tuple[int, int]=(0, 0),
    #                  bias: bool=False, 
    #                  rank:int=350,
    #         ):
    #         super().__init__()
    #         self.in_channels = in_channels
    #         self.out_channels = out_channels
    #         self.kernel_size = kernel_size
    #         self.stride = stride
    #         self.padding = padding
    #         self.bias = bias
    #         self.rank = rank
    #         self.k = self.kernel_size if isinstance(self.kernel_size, int) else self.kernel_size[0]
    #         self.s = self.stride if isinstance(self.stride, int) else self.stride[0]
    #         self.p = self.padding if isinstance(self.padding, int) else self.padding[0]
    #         self.pointwise_in = nn.Conv2d(in_channels=self.in_channels,
    #                                       out_channels=self.rank,
    #                                       kernel_size=1,
    #                                       stride=1,
    #                                       padding=0,
    #                                       bias=False)
    #         self.depthwise = nn.Conv2d(in_channels=self.rank,
    #                                    out_channels=self.rank,
    #                                    kernel_size=self.k,
    #                                    stride=self.s,
    #                                    padding=self.p,
    #                                    groups=self.rank,
    #                                    bias=False)
    #         self.pointwise_out = nn.Conv2d(in_channels=self.rank,
    #                                        out_channels=self.out_channels,
    #                                        kernel_size=1,
    #                                        stride=1,
    #                                        padding=0,
    #                                        bias=False)

    #     def forward(self, x):
    #         x = self.pointwise_in(x)
    #         x = self.depthwise(x)
    #         x = self.pointwise_out(x)
    #         return x

    # class MLConv(nn.Module):
    #     def __init__(self, 
    #                  in_channels: int, 
    #                  out_channels: int, 
    #                  kernel_size: Tuple[int, int]=(3, 3),
    #                  stride: Tuple[int, int]=(1, 1),
    #                  padding: Tuple[int, int]=(1, 1),
    #                  bias: bool=True, 
    #                  rank: int=10):
    #         """
    #         Multilinear Convolution (Scheme 2 - collapsed convolution).
    #         Args:
    #             in_channels: C
    #             out_channels: N
    #             kernel_size: (d_h, d_w)
    #             stride: stride for conv
    #             padding: padding for conv
    #             bias: include bias term
    #             rank: R (controls complexity)
    #         """
    #         super().__init__()
    #         self.in_channels = in_channels
    #         self.out_channels = out_channels
    #         self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
    #         self.stride = stride if isinstance(stride, tuple) else (stride, stride)
    #         self.padding = padding if isinstance(padding, tuple) else (padding, padding)
    #         self.rank = rank

    #         d_h, d_w = self.kernel_size

    #         # Learnable factors
    #         self.W1 = nn.Parameter(torch.randn(out_channels, rank, d_h))
    #         self.W2 = nn.Parameter(torch.randn(out_channels, rank, d_w))
    #         self.W3 = nn.Parameter(torch.randn(out_channels, rank, in_channels))

    #         if bias:
    #             self.bias = nn.Parameter(torch.zeros(out_channels))
    #         else:
    #             self.bias = None

    #         self.reset_parameters()

    #     def reset_parameters(self):
    #         nn.init.xavier_uniform_(self.W1)
    #         nn.init.xavier_uniform_(self.W2)
    #         nn.init.xavier_uniform_(self.W3)
    #         if self.bias is not None:
    #             nn.init.zeros_(self.bias)

    #     def _build_weight(self, device=None):
    #         """Construct collapsed kernel from multilinear factors."""
    #         d_h, d_w = self.kernel_size
    #         weight = torch.zeros(self.out_channels, self.in_channels, d_h, d_w, device=device)

    #         for n in range(self.out_channels):
    #             for r in range(self.rank):
    #                 # Spatial kernel (outer product of W1 and W2)
    #                 w12 = torch.outer(self.W1[n, r, :], self.W2[n, r, :])  # [d_h, d_w]
    #                 # Channel expansion
    #                 w3 = self.W3[n, r, :]  # [C]
    #                 weight[n] += torch.einsum("ij,c->cij", w12, w3)

    #         return weight

    #     def forward(self, x):
    #         weight = self._build_weight(device=x.device)
    #         return F.conv2d(
    #             x, weight, bias=self.bias, 
    #             stride=self.stride, padding=self.padding
    #         )
class MLConv(nn.Module):
    """
    Efficient implementation of MLconv based on Equation (6)
    from 'Improving Efficiency in CNN with Multilinear Filters'.

    Uses vectorized batched convolutions instead of Python loops:
      1) Mode-3 projection with 1x1 conv (expands to out_channels*rank)
      2) Mode-1 vertical depthwise conv
      3) Mode-2 horizontal depthwise conv
      4) Reshape + sum over rank
    """

    def __init__(self, 
                    in_channels: int, 
                    out_channels: int, 
                    kernel_size: Tuple[int]=(3, 3),
                    stride: Tuple[int, int]=(1, 1),
                    padding: Tuple[int, int]=(0, 0),
                    bias: bool=False, 
                    rank:int=None,
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        if rank is None:
            import sys
            argv = sys.argv
            rank = int(argv[argv.index('--rank')+1])
        self.rank = rank
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding

        if self.kernel_size == (1, 1):
            # fallback: standard conv
            self.impl = nn.Conv2d(in_channels, out_channels, 1,
                                  stride=self.stride, padding=self.padding,
                                  bias=bias)
            self.is_ml = False
        else:
            # MLconv scheme-1
            self.is_ml = True
            self.W3 = nn.Parameter(torch.randn(out_channels * rank, in_channels, 1, 1))
            self.W1 = nn.Parameter(torch.randn(out_channels * rank, 1, self.kernel_size[0], 1))
            self.W2 = nn.Parameter(torch.randn(out_channels * rank, 1, 1, self.kernel_size[1]))
            self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
            self.reset_parameters()

    def reset_parameters(self):
        if self.is_ml:
            nn.init.xavier_uniform_(self.W3)
            nn.init.xavier_uniform_(self.W1)
            nn.init.xavier_uniform_(self.W2)
            if self.bias is not None:
                nn.init.zeros_(self.bias)


    def forward(self, x):
        if not self.is_ml:
            return self.impl(x)

        B, C, H, W = x.shape
        x_proj = F.conv2d(x, self.W3, stride=1, padding=0)
        x_proj = F.conv2d(x_proj, self.W1,
                          stride=(self.stride[0], 1),
                          padding=(self.padding[0], 0),
                          groups=self.out_channels * self.rank)
        x_proj = F.conv2d(x_proj, self.W2,
                          stride=(1, self.stride[1]),
                          padding=(0, self.padding[1]),
                          groups=self.out_channels * self.rank)
        H_out, W_out = x_proj.shape[2], x_proj.shape[3]
        x_proj = x_proj.view(B, self.out_channels, self.rank, H_out, W_out).sum(dim=2)
        if self.bias is not None:
            x_proj = x_proj + self.bias.view(1, -1, 1, 1)

        return x_proj

    def __repr__(self):
        if self.is_ml:
            has_bias = self.bias is not None
        else:
            # In 1x1 fallback mode, MLConv delegates to self.impl (nn.Conv2d).
            has_bias = getattr(self.impl, "bias", None) is not None
        return "MLConv(in_channels={}, out_channels={}, kernel_size={}, stride={}, padding={}, rank={}, bias={})".format(
            self.in_channels, self.out_channels, self.kernel_size, self.stride, self.padding, self.rank, has_bias
        )



if __name__ == "__main__":
    import torch.nn.functional as F
    # import tensorly as tl
    # from tensorly.decomposition import parafac
    import matplotlib.pyplot as plt

    # from tensorly.cp_tensor import cp_to_tensor as kruskal_to_tensor

    # Set TensorLy to use PyTorch backend
    # tl.set_backend('pytorch')

    in_channels = 3
    out_channels = 100
    kernel_size = 3
    stride = 1
    padding = 1
    rank = 2
    
    # Set device to CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Move input tensor to CUDA device
    input_tensor = torch.randn(1, in_channels, 32, 32).to(device)

    # Initialize Conv2d and move it to CUDA device
    conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False).to(device)
    conv_params = sum(p.numel() for p in conv.parameters() if p.requires_grad)

    mlconv = MLConv(in_channels, out_channels, kernel_size, rank=rank, stride=stride, padding=padding, bias=False).to(device)
    mlconv_params = sum(p.numel() for p in mlconv.parameters() if p.requires_grad)

    # Theoretical params from paper: R(2d + C)N
    theory_mlconv = rank * (2*kernel_size + in_channels) * out_channels

    print(f"Standard Conv2d params: {conv_params}")
    print(f"MLconv (Eq.6, rank={rank}) params: {mlconv_params}")
    print(f"Theoretical MLconv params: {theory_mlconv}")
    print(f"Compression ratio: {conv_params/mlconv_params:.2f}x")

    # Check the correctness of MLConv
    x = torch.randn(1, 3, 32, 32).to(device)
    y_conv = conv(x)
    y_mlconv = mlconv(x)

    print(y_conv.shape, y_mlconv.shape)

    print(torch.allclose(y_conv, y_mlconv, atol=1e-5))

    y = mlconv(x).sum()
    y.backward()
    for name, p in mlconv.named_parameters():
        print(name, p.grad.norm())

    # Measure inference time for Conv2d
    # torch.cuda.synchronize()
    # start_event = torch.cuda.Event(enable_timing=True)
    # end_event = torch.cuda.Event(enable_timing=True)

    # start_event.record()
    # _ = conv(input_tensor)
    # end_event.record()
    # torch.cuda.synchronize()
    # conv_inference_time = start_event.elapsed_time(end_event)  # Time in milliseconds

    # ranks = list(range(1, out_channels * 2 + 1))
    # errors = []
    # ratios = []
    # mlconv_inference_times = []

    # weight_tensor = conv.weight.data.permute(2, 3, 1, 0)
    # original_weight_frobenius = torch.norm(weight_tensor) ** 2

    # for rank in ranks:
    #     factors = parafac(weight_tensor, rank=rank, init='svd')
    #     reconstructed = kruskal_to_tensor(factors)
    #     error = torch.norm(weight_tensor - reconstructed) ** 2 / original_weight_frobenius
    #     errors.append(error.item())

    #     spatial_1, spatial_2, input_channel, output_channel = factors.factors

    #     # Initialize MLConv and move it to CUDA device
    #     mlconv = MLConv(in_channels, out_channels, kernel_size, padding, stride, rank).to(device)
    #     mlconv.pointwise_in.weight.data = input_channel.T.unsqueeze(-1).unsqueeze(-1)
    #     depthwise_weights = torch.einsum('ir,jr->rij', spatial_1, spatial_2)
    #     mlconv.depthwise.weight.data = depthwise_weights.unsqueeze(1)
    #     mlconv.pointwise_out.weight.data = output_channel.unsqueeze(-1).unsqueeze(-1)

    #     # Measure inference time for MLConv
    #     torch.cuda.synchronize()
    #     start_event.record()
    #     _ = mlconv(input_tensor)
    #     end_event.record()
    #     torch.cuda.synchronize()
    #     mlconv_inference_time = start_event.elapsed_time(end_event)  # Time in milliseconds
    #     mlconv_inference_times.append(mlconv_inference_time)

    #     mlconv_params = sum(p.numel() for p in mlconv.parameters())
    #     ratios.append(mlconv_params / conv_params)

    # first_rank = ranks[0]
    # first_error = errors[0]
    # first_ratio = ratios[0]

    # print(f"Conv2d Inference Time: {conv_inference_time:.4f} ms")
    # print(f"Rank 1: Relative Error = {first_error:.4f}, Param Ratio = {first_ratio:.4f}, MLConv Inference Time = {mlconv_inference_times[0]:.4f} ms")

    # fig, ax1 = plt.subplots()

    # color = 'tab:red'
    # ax1.set_xlabel('CP Rank')
    # ax1.set_ylabel('Relative Error', color=color)
    # ax1.plot(ranks, errors, color=color, label='Relative Error')
    # ax1.tick_params(axis='y', labelcolor=color)

    # ax2 = ax1.twinx()
    # color = 'tab:blue'
    # ax2.set_ylabel('Parameter Ratio (MLConv / Conv2d)', color=color)
    # ax2.plot(ranks, ratios, color=color, label='Param Ratio')
    # ax2.tick_params(axis='y', labelcolor=color)

    # fig.tight_layout()
    # plt.title("Approximation Error and Parameter Ratio vs. CP Rank", pad=20)
    # plt.savefig("./src/mlconv/approximate-ratio_and_number_of_parameter_versus_rank.pdf")

    # # Print average MLConv inference time across ranks
    # avg_mlconv_time = sum(mlconv_inference_times) / len(mlconv_inference_times)
    # print(f"Average MLConv Inference Time: {avg_mlconv_time:.4f} ms")
