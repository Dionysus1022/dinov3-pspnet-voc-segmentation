# Lightweight Delivery Package

This folder is a lightweight review package for the `DINOv3 + PSPNet on PASCAL VOC` project.

It is designed for:

- quick reading
- project review
- course submission
- report checking

It is **not** a full reproduction package.

## What is included

- `README.md`
  Current project summary, method description, results, progress evaluation, and next-step analysis.
- `report/project_report.pdf`
  Project report PDF.
- `configs/`
  Core experiment configs for:
  - `DINOv3 + PSPNet`
  - `PSPNet baseline`
- `scripts/`
  Core train/eval/plot scripts used in the project.
- `src/pspnet_dinov3/`
  Custom project source code, especially the DINOv3 backbone wrapper and VOC helpers.
- `artifacts/results/dinov3_40k_miou_aacc_curve.png`
  Validation curve figure over the full 40k DINO training run.
- `artifacts/logs/`
  Key logs:
  - official PSPNet baseline evaluation
  - DINO 20k training
  - DINO 20k -> 40k resumed training

## What is intentionally excluded

- `data/`
  Not included because the VOC dataset is large and should be prepared locally.
- `third_party/`
  Not included in this lightweight package to keep size small.
- large model checkpoints such as `iter_20000.pth`, `iter_36000.pth`, `iter_40000.pth`
  These files are too large for lightweight sharing.
- temporary caches and compiled files

## Recommended use

- If the receiver only needs to understand the project:
  read `README.md`, open `project_report.pdf`, and inspect the figure and logs.
- If the receiver wants the full codebase and complete reproduction context:
  use the full GitHub repository version of this project.

## Full project note

The complete project should be provided separately through GitHub, including:

- full repository history
- `third_party/` dependencies
- dataset preparation details
- checkpoints if needed
- full experiment context

You can add your GitHub repository link here before delivery.
