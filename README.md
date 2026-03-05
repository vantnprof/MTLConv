# Multilinear Transformations: An Efficient Alternative to Deep Convolutions

This repository contains the code used for the CVPR 2026 submission:

**"Multilinear Transformations: An Efficient Alternative to Deep Convolutions"**

The main idea is to replace deeper convolution layers with **Multilinear Transformation Layers (MTLs)** that operate directly on activation tensors. The codebase includes:

1. CIFAR-10 classification experiments with ResNet-101.
2. DOTA-v1 oriented object detection experiments with YOLO11x.
3. Baseline, Low-Rank, MLConv, and MTL variants.
4. End-to-end scripts for training, evaluation, and forward speed table generation.

## 1) Repository Layout

```text
train_resnet.py                 # CIFAR-10/ResNet training
train_yolo11.py                 # DOTA-v1/YOLO11 training
evaluation_cifar10.py           # CIFAR checkpoint evaluation
evaluation_dotav1.py            # DOTA checkpoint evaluation
speedup_cifar10.py              # CIFAR forward-speed table generator
speedup_dotav1.py               # DOTA forward-speed table generator
src/mtl/                        # MTL modules and converters
src/lowrank/                    # Low-rank modules and converters
src/mlconv/                     # MLConv modules and converters
src/yolo11/config/              # YOLO model configs (vanilla, LR, MLConv, MTL)
src/yolo11/data/                # DOTA dataset YAML files
checkpoints/                    # Pretrained/reference checkpoints
result/                         # Generated plots/tables
```

## 2) Environment Setup

```bash
conda env create -f environment.yml
conda activate ultralytics_env
```

Optional (disable W&B logging if you only want local runs):

```bash
export WANDB_MODE=disabled
```

## 3) Dataset Setup

### CIFAR-10

CIFAR-10 is downloaded automatically by `train_resnet.py` and `speedup_cifar10.py` when needed.

### DOTA-v1

The default DOTA YAML expects:

```text
/work/datasets/DOTAv1
├── images
│   ├── train
│   ├── val
│   └── test
└── labels
    ├── train
    ├── val
    └── test
```

If your dataset path differs, edit:

```text
src/yolo11/data/dotav1.yaml
src/yolo11/data/dotav1_23.yaml
```

## 4) Reproduce Training Experiments

Run all commands from repository root.

### 4.1) Experiment 1: ResNet-101 on CIFAR-10

Paper settings: `epochs=200`, `batch=128`, `lr=1e-3`, `weight_decay=1e-5`.

#### Baseline (vanilla CNN)

```bash
python train_resnet.py \
  --model resnet101 \
  --data cifar10 \
  --num_classes 10 \
  --batch 128 \
  --epochs 200 \
  --learning_rate 0.001 \
  --weight_decay 1e-5 \
  --num_workers 16 \
  --exp_name Resnet101-CIFAR10
```

Reduced-data (2/5 split):

```bash
python train_resnet.py \
  --model resnet101 \
  --data cifar10 \
  --num_classes 10 \
  --batch 128 \
  --epochs 200 \
  --learning_rate 0.001 \
  --weight_decay 1e-5 \
  --fraction 0.4 \
  --num_workers 16 \
  --exp_name Resnet101-CIFAR10-25
```

#### Low-Rank baselines (K = 229, 260, 300)

```bash
for K in 229 260 300; do
  python train_resnet.py \
    --model lowrank_resnet101 \
    --rank ${K} \
    --data cifar10 \
    --num_classes 10 \
    --batch 128 \
    --epochs 200 \
    --learning_rate 0.001 \
    --weight_decay 1e-5 \
    --num_workers 16 \
    --exp_name "LR[K=${K}]-Resnet101-CIFAR10"
done
```

#### MLconv baselines (R = 4, 6, 8)

```bash
for R in 4 6 8; do
  python train_resnet.py \
    --model mlconv_resnet101 \
    --rank ${R} \
    --data cifar10 \
    --num_classes 10 \
    --batch 128 \
    --epochs 200 \
    --learning_rate 0.001 \
    --weight_decay 1e-5 \
    --num_workers 16 \
    --exp_name "MLconv[R=${R}]-Resnet101-CIFAR10"
done
```

#### MTL variants (T = 3, 15, 42)

`T=3`:

```bash
python train_resnet.py \
  --model mtl_resnet101 \
  --data cifar10 \
  --num_classes 10 \
  --batch 128 \
  --epochs 200 \
  --learning_rate 0.001 \
  --weight_decay 1e-5 \
  --num_workers 16 \
  --exp_name "MTL[T=3]-Resnet101-CIFAR10" \
  --replaces layer4.1.conv3 layer4.2
```

`T=15`:

```bash
python train_resnet.py \
  --model mtl_resnet101 \
  --data cifar10 \
  --num_classes 10 \
  --batch 128 \
  --epochs 200 \
  --learning_rate 0.001 \
  --weight_decay 1e-5 \
  --num_workers 16 \
  --exp_name "MTL[T=15]-Resnet101-CIFAR10" \
  --replaces layer3.20.conv3 layer3.21 layer3.22 layer4.0 layer4.1 layer4.2
```

`T=42`:

```bash
python train_resnet.py \
  --model mtl_resnet101 \
  --data cifar10 \
  --num_classes 10 \
  --batch 128 \
  --epochs 200 \
  --learning_rate 0.001 \
  --weight_decay 1e-5 \
  --num_workers 16 \
  --exp_name "MTL[T=42]-Resnet101-CIFAR10" \
  --replaces \
    layer3.11.conv3 layer3.12 layer3.13 layer3.14 layer3.15 layer3.16 \
    layer3.17 layer3.18 layer3.19 layer3.20 layer3.21 layer3.22 \
    layer4.0 layer4.1 layer4.2
```

### 4.2) Experiment 2: YOLO11x on DOTA-v1

Paper settings: `epochs=300`, `batch=16`, `imgsz=640`.

#### Baseline

```bash
python train_yolo11.py \
  --model_config src/yolo11/config/yolo11x-obb.yaml \
  --data src/yolo11/data/dotav1.yaml \
  --weights yolo11x.pt \
  --epochs 300 \
  --imgsz 640 \
  --batch 16 \
  --lr 0.001 \
  --device cuda \
  --exp_name "YOLO11x-DOTAv1"
```

#### Low-Rank baselines (K = 180, 220, 265, 300)

```bash
for K in 180 220 265 300; do
  python train_yolo11.py \
    --model_config src/yolo11/config/yolo11x-obb_lowrank.yaml \
    --rank ${K} \
    --data src/yolo11/data/dotav1.yaml \
    --weights yolo11x.pt \
    --epochs 300 \
    --imgsz 640 \
    --batch 16 \
    --lr 0.001 \
    --device cuda \
    --exp_name "LR[K=${K}]-YOLO11x-DOTAv1"
done
```

#### MLconv baselines (R = 1, 2, 4, 5)

```bash
for R in 1 2 4 5; do
  python train_yolo11.py \
    --model_config src/yolo11/config/yolo11x-obb_mlconv.yaml \
    --rank ${R} \
    --data src/yolo11/data/dotav1.yaml \
    --weights yolo11x.pt \
    --epochs 300 \
    --imgsz 640 \
    --batch 16 \
    --lr 0.001 \
    --device cuda \
    --exp_name "MLconv[R=${R}]-YOLO11x-DOTAv1"
done
```

#### MTL variants

`T=17`:

```bash
python train_yolo11.py \
  --model_config 'src/yolo11/config/yolo11x-obb_mtl[20,22].yaml' \
  --data src/yolo11/data/dotav1.yaml \
  --weights yolo11x.pt \
  --epochs 300 \
  --imgsz 640 \
  --batch 16 \
  --lr 0.001 \
  --device cuda \
  --exp_name "MTL[T=17]-YOLO11x-DOTAv1"
```

`T=24`:

```bash
python train_yolo11.py \
  --model_config 'src/yolo11/config/yolo11x-obb_mtl[17,19,20,22].yaml' \
  --data src/yolo11/data/dotav1.yaml \
  --weights yolo11x.pt \
  --epochs 300 \
  --imgsz 640 \
  --batch 16 \
  --lr 0.001 \
  --device cuda \
  --exp_name "MTL[T=24]-YOLO11x-DOTAv1"
```

`T=60`:

```bash
python train_yolo11.py \
  --model_config 'src/yolo11/config/yolo11x-obb_mtl[8,9,10,13,16,17,19,20,22].yaml' \
  --data src/yolo11/data/dotav1.yaml \
  --weights yolo11x.pt \
  --epochs 300 \
  --imgsz 640 \
  --batch 16 \
  --lr 0.001 \
  --device cuda \
  --exp_name "MTL[T=60]-YOLO11x-DOTAv1"
```

`T=61`:

```bash
python train_yolo11.py \
  --model_config 'src/yolo11/config/yolo11x-obb_mtl[7,8,9,10,13,16,17,19,20,22].yaml' \
  --data src/yolo11/data/dotav1.yaml \
  --weights yolo11x.pt \
  --epochs 300 \
  --imgsz 640 \
  --batch 16 \
  --lr 0.001 \
  --device cuda \
  --exp_name "MTL[T=61]-YOLO11x-DOTAv1"
```

Reduced-data DOTA (2/3) uses:

```text
src/yolo11/data/dotav1_23.yaml
```

Use the same commands above and replace `--data src/yolo11/data/dotav1.yaml` with `--data src/yolo11/data/dotav1_23.yaml`.

## 5) Reproduce Evaluation

### CIFAR-10 checkpoint evaluation

```bash
python evaluation_cifar10.py \
  --checkpoint 'checkpoints/cifar10/best_MTL[T=42]-Resnet101-CIFAR10_model.pth' \
  --arch resnet101 \
  --method auto \
  --batch_size 128 \
  --download \
  --device cuda
```

### DOTA-v1 checkpoint evaluation

```bash
python evaluation_dotav1.py \
  --checkpoint 'checkpoints/dotav1/best_MTL[T=17]-YOLO11x-DOTAv1.pt' \
  --method auto \
  --data src/yolo11/data/dotav1.yaml \
  --split val \
  --imgsz 640 \
  --batch 16 \
  --workers 8 \
  --device cuda
```

## 6) Reproduce Forward-Speed Tables

### CIFAR-10 speed table (paper setting, batch=1)

```bash
python speedup_cifar10.py \
  --mode table \
  --arch resnet101 \
  --device cuda \
  --batch_size 1 \
  --repeats 3 \
  --warmup_batches 10 \
  --num_workers 8 \
  --table_output result/cifar10/forward_speed_table_rows.tex
```

Subset timing (1000 samples):

```bash
python speedup_cifar10.py \
  --mode table \
  --arch resnet101 \
  --device cuda \
  --batch_size 1 \
  --repeats 3 \
  --warmup_batches 10 \
  --max_batches 1000 \
  --num_workers 8 \
  --table_output result/cifar10/forward_speed_table_rows_1k.tex
```

### DOTA-v1 speed table (paper setting, batch=1)

```bash
python speedup_dotav1.py \
  --mode table \
  --table_variant full \
  --device cuda \
  --batch 1 \
  --repeats 3 \
  --workers 8 \
  --show_row_progress \
  --allow_arch_fallback \
  --table_output result/dotav1/forward_speed_table_rows.tex
```

Subset timing (first 1000 samples from selected split):

```bash
python speedup_dotav1.py \
  --mode table \
  --table_variant full \
  --device cuda \
  --batch 1 \
  --repeats 3 \
  --workers 8 \
  --show_row_progress \
  --allow_arch_fallback \
  --max_samples 1000 \
  --table_output result/dotav1/forward_speed_table_rows_1k.tex
```

Note: if `--split val` is used, DOTA-v1 val has ~458 images, so `--max_samples 1000` falls back to all available val samples.

## 7) Outputs and Checkpoints

1. ResNet training checkpoints are written to `output/` by default.
2. YOLO training artifacts are written under `output/<project>/<exp_name>/`.
3. Speed table rows are written to the path passed in `--table_output`.

## 8) Notes

1. Run with fixed seeds for fair comparisons.
2. Keep the same split, batch, and timing flags across baseline and methods when reporting normalized speedups.
3. For strict apple-to-apple speed comparisons in DOTA, provide all row checkpoints or use `--no_checkpoints` to force architecture-only builds consistently.


## Contact information: vantn.prof@gmail.com