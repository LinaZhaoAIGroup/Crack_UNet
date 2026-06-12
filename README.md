# Additive Manufacturing Crack Detection and Segmentation

A PyTorch-based enhanced UNet++ semantic segmentation project for image crack detection. The model extends standard UNet++ with crack-specific modules: LTOM (Long-Thin Object Enhancement) and LCE (Local Connectivity Enhancement).

## Directory Structure

```
├── train.py                 # Training entry point
├── predict.py               # Inference (single image / video / batch / ONNX)
├── unet.py                  # Inference wrapper (model loading + prediction + visualization)
├── get_miou.py              # Calculate mIoU on validation set
├── json_to_dataset.py       # Convert JSON annotations to VOC dataset format
├── summary.py               # Print model architecture summary
├── parm.py                  # Print model parameter count
│
├── nets/                    # Model definitions
│   ├── IMU.py               # Enhanced UNet++ (LTOM + LCE + UpBilinear)
│   ├── UNet2Plus.py         # Standard UNet++
│   └── ...                  # Training helper modules
│
├── utils/                   # Utility modules
│   ├── dataloader.py        # Data loading & augmentation
│   ├── callbacks.py         # Training callbacks (loss logging, mIoU evaluation)
│   ├── utils_fit.py         # Per-epoch training logic
│   ├── utils_metrics.py     # Segmentation metrics
│   └── utils.py             # General utility functions
│
├── data/                    # CrackII dataset
│   ├── ImageSets/           # train.txt / val.txt
│   ├── JPEGImage/           # Original images (.jpg)
│   └── SegmentationClass/   # Labels (.png)
│
├── data1/                   # CrackI dataset
│   ├── ImageSets/
│   ├── JPEGImage/
│   └── SegmentationClass/
│
├── data_sample/             # Sample images for testing
│
└── weight/                  # Pretrained weights
    ├── crackI_best_epoch_weights.pth
    └── crackII_best_epoch_weights.pth
```

## Resources

- Pretrained weights: [Download](https://ihepbox.ihep.ac.cn/ihepbox/index.php/apps/files/?dir=/weight&fileid=164783073)
- GIF time-series data: [Download](https://ihepbox.ihep.ac.cn/ihepbox/index.php/apps/files/?dir=/data&fileid=164782925)

## Requirements

- Python 3.7+
- PyTorch 1.7+
- opencv-python, PIL, numpy, matplotlib, tqdm, scipy
- tensorboard (optional, for training visualization)

## Quick Start

### 1. Prediction

Use sample images in `data_sample/` to test predictions:

```bash
# Set mode = "predict" in predict.py for single-image mode, then run:
python predict.py
```

Available modes:
- `predict` — Single image prediction
- `dir_predict` — Batch prediction for a directory

### 2. Training

```bash
python train.py
```

Key parameters to adjust in `train.py` before training:
- `num_classes` — Number of classes (background + target classes)
- `dataset_path` — Dataset root directory
- `input_shape` — Input dimensions
- `UnFreeze_Epoch` — Total training epochs
- `save_dir` — Weight save directory

## Dataset Format

The dataset directory must contain three subdirectories:

```
data/
├── ImageSets/train.txt      # One image name per line (without extension)
├── ImageSets/val.txt
├── JPEGImage/xxx.jpg        # Original images
└── SegmentationClass/xxx.png # Labels (pixel 0=background, 1=target)
```
