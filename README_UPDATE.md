# ALM-DETR submission reproducibility update

**Status: additional tools, not a validated manuscript reproduction.**

Apply these files **on top of** the live repository; preserve `almdetr/`, `run.py`, and existing configs. New utilities do not turn the RT-DETR-inspired prototype into the official RT-DETR-L implementation. No dataset, model weights, claims of measured performance, or manuscript experimental results have been supplied.

## Install

From repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install Pillow
python -m pytest -q
```

## Inspect the real dataset

```bash
python -m datasets.audit --data data --manifest data/split_manifest.csv --output runs/dataset_audit.json
```

Checks image readability, single-class normalized annotations, missing labels, lesion sizes, exact cross-partition duplicate bytes and (when manifest supplied) source-group leakage. Cryptographically identical files are only one of several leakage risks; visually near-identical photos and plant IDs also require expert verification.

## Evaluate actual saved predictions

```bash
python -m scripts.evaluate_predictions --input runs/test_predictions.json --output runs/test_metrics.json --confidence 0.25
```

Predictions are normalized `cx,cy,w,h`, with per-box confidence scores; use only predictions exported from a trained checkpoint. AP uses single-class 101-point interpolation. The manuscript's normalized-area size categories are **not COCO's official area thresholds**. A fully COCO-conformant benchmark additionally requires a COCO JSON export and pycocotools evaluator. Confidence threshold must be selected on validation data. No fabricated prediction JSON is bundled.

## Measured multi-seed statistics

`measurements.csv` should have columns `model,seed,AP50_95`. Generate it from real runs.

```bash
python -m statistical_analysis.analyze measurements.csv --out runs/seed_summary.json
```

For **paired independent acquisition-group measurements**, use columns `group,model,AP50_95`, then:

```bash
python -m statistical_analysis.analyze group_metrics.csv --bootstrap --model-a ALM-DETR --model-b RT-DETR-L
```

The bootstrap method implemented here samples paired groups (not individual lesions); it is exploratory and assumes the group-level metric is appropriate for the question. A final AP comparison should bootstrap raw image predictions by group, recalculating dataset-level AP per resample. Five random seeds alone do not establish geographic generalizability.

## Deterministic field perturbations

```bash
python -m robustness.perturbations --input image.jpg --output perturbed.jpg --type low_brightness --severity 1
```

Types: `low_brightness`, `high_brightness`, `low_contrast`, `gaussian_noise`, `gaussian_blur`, `partial_occlusion`. Severity indices are 0,1,2. Perturbation images are generated on demand; no robustness accuracy results are generated unless trained models are evaluated. Occlusion coordinates and color-constant background are reproducible but may not perfectly reflect natural occlusion.

## Critical outstanding steps before scientific submission

1. Replace or rigorously align the prototype with **official RT-DETR-L implementation**, including pretrained checkpoint provenance, matching, encoder, CCFM, denoising and decoder details. **A0 is not official RT-DETR-L**.
2. Verify actual **1,200 images**, **~6,000 lesions**, dataset split, healthy negatives, licenses and field metadata; currently these are manuscript targets, not verified in this package.
3. Train each baseline and ablation using exactly documented optimizer, augmentation, matching, resolution, precision and seeds.
4. Export trained checkpoints, predictions, logs and hardware timing measurements, then generate all manuscript tables from those outputs. No measured model accuracies, P values or FPS can be claimed from this update.
5. Set dataset/software licenses with rights-holder approval (none is assumed), publish authorized data and artifacts or provide controlled access, and archive a versioned software release with DOI.
6. Add a complete COCO evaluation pipeline and size-bin definitions aligned to the manuscript; test on the designated held-out test data **once model selection is finalized**.
7. Complete independent location/season validation only when truly independent data exist; synthetic perturbations are not a substitute.

For further detail see `docs/REPRODUCIBILITY.md` and `datasets/README.md`.

## Connect metrics to actual prototype checkpoints

After real training has produced `runs/full42/best.pt`:

```bash
python -m scripts.export_predictions --checkpoint runs/full42/best.pt --data data --split test --output runs/test_predictions.json
python -m scripts.evaluate_predictions --input runs/test_predictions.json --output runs/test_metrics.json
python -m scripts.benchmark --checkpoint runs/full42/best.pt --repeats 100 --output runs/latency.json
```

This prediction exporter converts detector boxes from the letterboxed input coordinate system back to the **original uncropped image** for the custom lesion-size categories. Box-level AP is single-class 101-point interpolation, not an official COCO leaderboard result. The latency script uses synthetic tensors at the trained resolution and only measures model inference (CUDA synchronized). The reported throughput must not be described as real-world end-to-end FPS.

To train a real sequence of seeds, use `python -m scripts.multi_seed --data data --config configs/full.json --output runs/multiseed`. Add `--evaluate-test` only after all model development has been completed and the test evaluation protocol is frozen. Every invocation trains models and can take substantial GPU resources; these commands have **not** been executed on the private dataset.

## Run real robustness inference using a trained checkpoint

```bash
python -m robustness.evaluate --checkpoint runs/full42/best.pt --data data --split test --output runs/robustness.json
```

This evaluates actual predictions against original annotations for six pixel perturbation types at three severities, plus unmodified originals. It requires a real checkpoint and private dataset and has **not** been run here. Synthetic perturbations alone cannot justify multi-location or multi-season validation claims.

**Merge safety:** the update contains `GITIGNORE_ADDITIONS.txt`, not a replacement `.gitignore`. Manually append any missing patterns to the existing repository `.gitignore`. Do not replace the repository's existing ignore file.
