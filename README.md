---
title: Industrial Defect Detection
emoji: 🏭
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.1
app_file: app.py
pinned: false
---

# Industrial Surface Defect Detection

A four-class industrial surface-defect segmentation demo.

## Model

- U-Net with a ResNet34 encoder
- FPN with an EfficientNet-B2 encoder
- Ensemble: 35% U-Net + 65% FPN
- Four-way test-time augmentation: original, horizontal flip, vertical flip,
  and horizontal + vertical flip
- Class-specific probability thresholds and connected-component filtering

## Input processing

Images are converted to grayscale, resized to 128 × 800, and normalized to
[0, 1], matching the inference preprocessing in the training notebook.

## Required model files

Place these files in `weights/`:

- `best_pretrained_unet.pth`
- `best_additional_fpn.pth`

The scratch U-Net checkpoint is not used by the notebook's final ensemble.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

The first launch loads both checkpoints into memory. CPU inference may take
longer than GPU inference.
