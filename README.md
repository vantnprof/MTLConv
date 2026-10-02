# MTLConv: Depth- and Rank-Selective Multilinear Transformation Layers

**For Compact CNNs**

Research implementation by **Van Tien Nguyen**, **Mayur Dhanaraj**, and **Panagiotis Markopoulos** for **“Depth- and Rank-Selective Multilinear Transformation Layers for Compact CNNs,”** to appear in the **60th Asilomar Conference on Signals, Systems, and Computers (2026)**.

MTLConv replaces selected convolutional layers with **Multilinear Transformation Layers (MTLs)**. Each MTL applies learned transformations along the channel, height, and width dimensions of an activation tensor. The repository includes classification with ResNet-101 on CIFAR-10, oriented object detection with YOLO11x on DOTA-v1, and an additional ResNet-50/ImageNet-1K training driver.

- **D-MTL (depth-selective):** replace the last `T` eligible convolutional layers.
- **Rk-MTL (rank-selective):** replace eligible layers whose normalized effective rank, measured from a reference checkpoint, is below `tau`.
- **Comparisons:** vanilla CNNs, low-rank convolutions, and MLConv.
- **Analysis:** checkpoint evaluation, parameter counts, multiplication costs, forward latency, and accuracy/mAP plots.

The CNN experiments are implemented in **PyTorch**.

## Installation

Use **Python 3.12**, matching the supplied [Conda environment](environment.yml). Run commands from the repository root in a Bash-compatible shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The requirements pin the direct experiment dependencies from `environment.yml`. For a specific CUDA or CPU build, install the matching `torch==2.7.0` and `torchvision==0.22.0` wheels using the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) before installing the requirements.

Alternatively, use the original Conda environment:

```bash
conda env create -f environment.yml
conda activate ultralytics_env
```

Disable Weights & Biases logging for local runs without an account:

```bash
export WANDB_MODE=disabled
```

## Quick start

Check an MTL forward pass and gradients locally, without downloading data:

```bash
python - <<'PY'
import torch
from src.mtl.mtl import MTL

torch.manual_seed(2505)
x = torch.randn(2, 3, 32, 32, requires_grad=True)
layer = MTL(3, 8, kernel_size=3, padding=1)
y = layer(x)
y.square().mean().backward()
assert y.shape == (2, 8, 32, 32)
assert x.grad is not None
assert all(p.grad is not None for p in layer.parameters())
print("Output shape:", tuple(y.shape))
print("Trainable parameters:", sum(p.numel() for p in layer.parameters()))
PY
```

MTL spatial matrices initialize on the first forward pass. Initialize the model at the intended input resolution before counting parameters or constructing an optimizer. Changing the input dimensions can reinitialize the transformation matrices.

For a short CIFAR-10 training run:

```bash
python train_resnet.py \
  --model resnet101 --method dmtl --T 3 \
  --data cifar10 --num_classes 10 \
  --epochs 1 --batch 32 --fraction 0.01 --num_workers 2 \
  --learning_rate 0.001 --weight_decay 1e-5 \
  --exp_name quickstart-dmtl --output_dir output/quickstart
```

CIFAR-10 downloads automatically to `data/`. This run checks training and checkpoint creation; it is too short to reproduce research accuracy. The best and final checkpoints are saved as `output/quickstart/best_quickstart-dmtl_model.pth` and `output/quickstart/quickstart-dmtl_model.pth`. Add `--device cpu` to run without CUDA.

## Experiments

### ResNet-101 on CIFAR-10

The commands below use 200 epochs, batch size 128, learning rate `0.001`, and weight decay `1e-5`, with seed 2505 by default. The learning rate is explicit because the script default is `0.0003`.

Train the vanilla reference:

```bash
python train_resnet.py \
  --model resnet101 --method vanilla --data cifar10 \
  --num_classes 10 --epochs 200 --batch 128 \
  --learning_rate 0.001 --weight_decay 1e-5 \
  --exp_name Resnet101-CIFAR10
```

Train a depth-selective variant:

```bash
python train_resnet.py \
  --model resnet101 --method dmtl --T 3 --data cifar10 \
  --num_classes 10 --epochs 200 --batch 128 \
  --learning_rate 0.001 --weight_decay 1e-5 \
  --exp_name 'D-MTL[T=3]-Resnet101-CIFAR10'
```

Train a rank-selective variant using the vanilla checkpoint for layer selection:

```bash
python train_resnet.py \
  --model resnet101 --method rkmtl --tau 0.9 \
  --selection_checkpoint output/best_Resnet101-CIFAR10_model.pth \
  --data cifar10 --num_classes 10 --epochs 200 --batch 128 \
  --learning_rate 0.001 --weight_decay 1e-5 \
  --exp_name 'Rk-MTL[tau=0.9]-Resnet101-CIFAR10'
```

For these CIFAR-10 strategies, eligible convolutions exclude 1×1 kernels. Rk-MTL unfolds each reference weight tensor into a matrix with output channels as rows. It normalizes singular values into probabilities, computes `exp(entropy) / min(matrix.shape)`, and selects layers strictly below `tau`. The selection checkpoint supplies the scoring weights; it does not initialize CIFAR-10 training weights.

For low-rank and MLConv comparisons, use the same training settings with these method arguments:

| Method | Arguments | Example ranks |
| --- | --- | --- |
| Low-rank | `--method lowrank --rank K` | `K = 229, 260, 300` |
| MLConv | `--method mlconv --rank R` | `R = 4, 6, 8` |

Manual MTL replacement remains available through `--model mtl_resnet101 --replaces LAYER ...`. For the reduced CIFAR-10 experiment, add `--fraction 0.4` and choose a separate experiment name. The selection count `T` refers to eligible convolution modules in the current automatic strategy; legacy names and replacement lists should be checked before comparing configurations.

### YOLO11x on DOTA-v1

The dataset configuration [dotav1.yaml](src/yolo11/data/dotav1.yaml) expects this local layout:

```text
/work/datasets/DOTAv1/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

Set `path` in the YAML to your dataset root. Labels must use the Ultralytics oriented-bounding-box format. The reduced-data configuration is [dotav1_23.yaml](src/yolo11/data/dotav1_23.yaml); prepare its referenced subset before using it.

Train the vanilla reference:

```bash
python train_yolo11.py \
  --model_config src/yolo11/config/yolo11x-obb.yaml --method vanilla \
  --data src/yolo11/data/dotav1.yaml --weights yolo11x.pt \
  --epochs 300 --imgsz 640 --batch 16 --lr 0.001 --device cuda \
  --exp_name YOLO11x-DOTAv1
```

Train a depth-selective variant:

```bash
python train_yolo11.py \
  --model_config src/yolo11/config/yolo11x-obb.yaml --method dmtl --T 17 \
  --data src/yolo11/data/dotav1.yaml --weights yolo11x.pt \
  --epochs 300 --imgsz 640 --batch 16 --lr 0.001 --device cuda \
  --exp_name 'D-MTL[T=17]-YOLO11x-DOTAv1'
```

For Rk-MTL, replace `--method dmtl --T 17` with `--method rkmtl --tau 0.9 --selection_checkpoint PATH_TO_VANILLA_CHECKPOINT` and choose a new experiment name. Automatic YOLO selection excludes 1×1 convolutions and detection-head modules. The threshold is an example setting; the resulting replacement count depends on the reference weights.

For low-rank comparisons, use `yolo11x-obb_lowrank.yaml`, `--method lowrank`, and `--rank K` (`180, 220, 265, 300`). For MLConv, use `yolo11x-obb_mlconv.yaml`, `--method mlconv`, and `--rank R` (`1, 2, 4, 5`). Legacy MTL YAML configurations are also provided in `src/yolo11/config/`.

### Additional ImageNet-1K experiments

`train_resnet50_imagenet1k.py` supports vanilla, low-rank, MLConv, D-MTL, and Rk-MTL training, including distributed execution. Supply ImageNet-1K separately in `ImageFolder` layout with `train/CLASS/` and `val/CLASS/` directories.

```bash
python train_resnet50_imagenet1k.py \
  --data_dir /path/to/imagenet1k --method dmtl --T 3 \
  --epochs 90 --batch_size 128 --no_wandb \
  --exp_name ResNet50-ImageNet1K-DMTL-T3
```

Use `--K` for low-rank, `--R` for MLConv, or `--tau` with `--selection_checkpoint` for Rk-MTL. This driver has its own optimization and eligibility settings; consult its `--help` before comparing it with CIFAR-10 runs.

## Evaluation and performance analysis

Evaluate a CIFAR-10 checkpoint:

```bash
python evaluation_cifar10.py \
  --checkpoint output/quickstart/best_quickstart-dmtl_model.pth \
  --arch resnet101 --method auto --batch_size 128 --download --device cuda
```

Evaluate an existing DOTA-v1 checkpoint:

```bash
python evaluation_dotav1.py \
  --checkpoint 'checkpoints/dotav1/best_MTL[T=17]-YOLO11x-DOTAv1.pt' \
  --method auto --data src/yolo11/data/dotav1.yaml \
  --split val --imgsz 640 --batch 16 --workers 8 --device cuda
```

Generate parameter, multiplication-cost, and latency tables:

```bash
python benchmark_resnet101_cifar10_exp1.py --device cuda
python benchmark_yolo11x_dotav1_exp2.py --device cuda
```

These benchmark drivers use synthetic inputs and configured reference checkpoints/CSV files. Inspect `--help` to set checkpoint paths, timing budgets, and output files. They write CSV, JSON, and LaTeX tables under `result/` by default.

The `speedup_cifar10.py` and `speedup_dotav1.py` drivers additionally measure dataset forward speed. Use consistent devices, input sizes, batch sizes, warmup, and timing budgets across methods. Checkpoint-based and architecture-only measurements represent different comparisons. Parameter savings alone do not establish a latency improvement.

Archived plots and tables are under [result/](result/). Plotting scripts are in `utils/`; their `--help` output describes CSV inputs and figure destinations. Full training and timing runs require substantially more compute than the quick start.

## Repository layout

```text
src/
  mtl/                         Multilinear layers and CNN conversion
  lowrank/                     Low-rank convolution comparisons
  mlconv/                      MLConv comparisons
  resnet/                      Local ResNet implementations
  yolo11/config/               YOLO model configurations
  yolo11/data/                 DOTA dataset configurations
train_resnet.py                CIFAR-10 training
train_yolo11.py                YOLO11 training
train_resnet50_imagenet1k.py    Additional ImageNet-1K training
evaluation_*.py               Checkpoint evaluation
benchmark_*.py                Parameter/cost/latency table generation
speedup_*.py                  Dataset forward-speed analysis
redundancy_quantify.py         Convolution weight/rank analysis
utils/                         Selection, dataset, and plotting utilities
checkpoints/                   Local reference checkpoints
result/                        Experiment plots and tables
output/                        Training checkpoints and run artifacts
requirements.txt               Python experiment dependencies
environment.yml                Original Conda environment snapshot
```

ResNet checkpoints default to `output/`; YOLO artifacts are organized under `output/<project>/<exp_name>/`. Use distinct experiment names and output paths to preserve earlier runs. Reference checkpoints and datasets must be available locally for commands that use them.

## Validation

Run the MTL check above to verify forward computation and differentiation. The MTL module also includes a standalone demonstration:

```bash
python -m src.mtl.mtl
```

The legacy `src/mtl/test_mtl.py` imports `MultilinearTransformationLayer`, which is no longer exported by `src.mtl`; it requires an update before it can serve as automated validation. The quick-start checks do not validate full training accuracy or reproduce archived results.

## Citation

```bibtex
@inproceedings{nguyen2026mtl,
  author    = {Nguyen, Van Tien and Dhanaraj, Mayur and Markopoulos, Panagiotis},
  title     = {Depth- and Rank-Selective Multilinear Transformation Layers for Compact {CNNs}},
  booktitle = {Proceedings of the 60th Asilomar Conference on Signals, Systems, and Computers},
  address   = {Pacific Grove, CA, USA},
  publisher = {IEEE},
  month     = oct,
  year      = {2026},
  note      = {To appear}
}
```

## Contact

**Van Tien Nguyen**

[vantn.prof@gmail.com](mailto:vantn.prof@gmail.com) · [Personal website](https://vantnprof.github.io)
