# ALM-DETR

Lesion-aware multi-scale detection transformer for arecanut anthracnose detection under field conditions.

**Research prototype, not a validated release.** This is a self-contained PyTorch implementation of the proposed LAAM, AMFM and LSLF on an RT-DETR-inspired detector. It uses ResNet-50, a deepest-level transformer encoder, top-k query selection, sparse multi-scale sampling and iterative box refinement. It is **not** the official RT-DETR-L implementation, does not load its checkpoints, and omits official denoising training, IoU-aware query selection and exact CCFM/decoder implementation. A0 is an internal reference, not official RT-DETR-L. Do not report comparisons as official RT-DETR-L or manuscript performance until separately validated. No measured accuracy, FPS or pretrained detector weights are supplied.

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

For GPU training install a compatible CUDA-enabled PyTorch/torchvision pair using https://pytorch.org/get-started/locally/ before installing remaining requirements. Python 3.11 recommended. CPU is suitable for smoke tests. Reduce batch size if GPU memory is insufficient. Default full configuration uses FP32, 640px, 300 epochs, batch 16, AdamW, warmup/cosine and gradient clipping. No AMP implemented. Optional `pretrained: true` loads ImageNet ResNet-50 weights, not COCO RT-DETR weights; inputs currently use /255 normalization (adapt preprocessing consistently if testing pretrained backbone).

## Data

Single class 0, YOLO normalized `class cx cy width height` in original image coordinates. Empty text files for verified negatives. Use independent plant/acquisition groups, never augmented copies across splits. Directory:

```
data/images/train/*.jpg
data/images/val/*.jpg
data/images/test/*.jpg
data/labels/train/*.txt
data/labels/val/*.txt
data/labels/test/*.txt
```

Optional `python prepare_split.py manifest.csv --output data` uses columns `image,label,group`, paths relative to current directory, approximate 70/15/15 group counts, not stratified by lesion size. Audit split manifest and duplicates before training. Use fresh output folder. Letterboxing transforms boxes; train-only flip and brightness augmentation. No dataset or personal images bundled.

## Train / evaluate / infer

```powershell
python run.py train --config configs/full.json --data data --output runs/full42 --seed 42
python run.py eval --checkpoint runs/full42/best.pt --data data --split test --output runs/test42
python run.py infer --checkpoint runs/full42/best.pt --image data/images/test/example.jpg --output runs/example --confidence 0.25
```

Inference writes annotated letterboxed image and NPZ containing actual LAAM maps and AMFM weights for each target scale. Confidence threshold is illustrative; select on validation data. Evaluator reports custom single-class 101-point AP50/AP75/AP50:95 (fractions); not official COCO evaluator. Additional utilities support custom lesion-size evaluation, exploratory bootstrap analysis, robustness evaluation and model-only latency measurement. See README_UPDATE.md for instructions and limitations. Training saves best validation AP checkpoint and JSON history; checkpoint initialization is not optimizer resume.

## Ablation

A0 baseline; A1 LAAM; A2 feature-only AMFM; A3 LSLF; A4 LAAM+AMFM; A5 LAAM+LSLF; A6 feature-only AMFM+LSLF; A7 full. Use seeds 42,123,2024,2025,2026 and independent output paths:

```powershell
foreach ($seed in 42,123,2024,2025,2026) {
  python run.py train --config configs/A7.json --data data --output "runs/A7_$seed" --seed $seed
}
```

LSLF applies only to primary matched regression, normalized over matched positives in the batch; auxiliary losses are unweighted. LAAM targets use max of anisotropic Gaussian maps, BCE + Dice. AMFM softmax is across source scales for each target location. Feature-only AMFM is not a strict factorial equivalent. Current Gaussian coordinates and LSLF areas use letterboxed input coordinates; manuscript size categories based on original normalized area require separate evaluation. Augmentation and classification/matching costs are simplified relative to official RT-DETR.

## Figures

```powershell
python figures.py --figure 8 --proposed runs/example/features.npz --labels data/labels/test/example.txt --output Figure_8
python figures.py --figure 7 --baseline runs/base/features.npz --proposed runs/example/features.npz --labels data/labels/test/example.txt --output Figure_7
```

For Figure 7 provide four matching paths in each list for four rows; same image and letterbox size for both models. Figure 8 uses stride-8 LAAM and AMFM target grid, with Gaussian target defaults matching full configuration. Change target settings if training config differs. Use only verified annotations and actual trained checkpoints.

## Publication and release

Before public release, verify authorship, institutional permissions, dataset rights, license and exact architecture alignment. No license granted yet; choose one with co-authors. Cite Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection*, CVPR 2024, for the inspiration. Manuscript citation pending. Never substitute hypothetical tables for measured results.

## Extended reproducibility toolkit

The repository includes additional utilities supporting dataset
validation, experimental evaluation and research reproducibility.

| Component | Location |
|---|---|
| Dataset integrity and leakage audit | `datasets/` |
| Detection and lesion-size metrics | `evaluation/` |
| Robustness evaluation | `robustness/` |
| Statistical analysis | `statistical_analysis/` |
| Prediction export and benchmarking | `scripts/` |
| Baseline configurations and guidance | `configs/baselines/` |
| Reproducibility documentation | `docs/` |
| Experimental results documentation | `results/` |
| Automated software tests | `tests/` |

### Extended documentation

- [Reproducibility toolkit guide](README_UPDATE.md)
- [Dataset preparation and validation](datasets/README.md)
- [Reproducibility and evidence register](docs/REPRODUCIBILITY.md)
- [Baseline implementation guidance](configs/baselines/README.md)
- [Experimental results](results/README.md)
- [Change history](CHANGELOG.md)

### Software validation

The implementation has been tested locally on Windows using
Python 3.11.1. All 10 automated tests passed.

These tests verify software functionality and do not establish
the experimental detection performance of ALM-DETR.
