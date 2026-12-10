# Reproducibility and evidence register

## Architecture truthfulness

The currently published `almdetr/model.py` is a custom ResNet50-based transformer-inspired detector. The module names LAAM, AMFM and LSLF appear, but this alone does not establish architectural or parameter equivalence with RT-DETR-L. The author's existing README specifically notes missing official denoising training, IoU-aware query selection and exact CCFM/decoder implementation. Do not compare custom A0 checkpoint values as if they were from official RT-DETR-L.

## Provenance requirements

- Exact Git commit SHA for each baseline and every third-party code dependency.
- Dataset collection date ranges, location and acquisition protocol; keep protected personnel/location details out of public manifests.
- Annotation guidelines, category mapping, negative images, duplicate and group leakage verification, dataset version and SHA256 manifest.
- Original-image vs augmented counts; plant/source groups and hold-out boundaries.
- Original-coordinate lesion-size boundaries with explicit normalization; never silently use letterboxed area.
- Model initialization, optimizer, batch size, number of workers, augmentation, schedule, AMP/FP32, gradient clipping, seeds and GPU model.
- Checkpoint identifiers, prediction exports, validation-selected thresholds and test-set access log.
- Record image and model-only latency separately; report batch size, warmup count, repetitions, CUDA synchronization and runtime environment.
- Evaluation script versions, bootstrapping unit and multiplicity correction; report uncertainty, not just point estimates.
- Independent geographic and seasonal hold-outs with their own sampling dates if claimed.

## Evidence levels

| Tier | Appropriate claim |
| --- | --- |
| Design described | Proposed component and protocol are documented. |
| Code tested | Unit/smoke tests verify a function executes on synthetic small inputs. |
| Experiment reproduced | Actual dataset, checkpoint, log and deterministic script reproduce a specified numerical result. |
| External generalization | Separate acquisition locations/seasons measured with a frozen model. |

Do **not** enter hypothetical manuscript table numbers into results CSV files. An empty `results/` directory is expected until training is actually completed. Retain the original manuscript figures unchanged; visualizer outputs from synthetic data cannot be presented as experimental model predictions.
