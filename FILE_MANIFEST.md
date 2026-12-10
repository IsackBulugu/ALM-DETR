# Update manifest

This update is an overlay for `IsackBulugu/ALM-DETR`, inspected at main commit `c718e4e63088acb1e26a1b2571b5720780520541` on 2026-12-10.

New utilities: `datasets/audit.py`, `evaluation/metrics.py`, `statistical_analysis/analyze.py`, `robustness/perturbations.py`, `robustness/evaluate.py`, `scripts/evaluate_predictions.py`, `scripts/export_predictions.py`, `scripts/benchmark.py`, `scripts/multi_seed.py`, and `tests/test_submission_utils.py`.

New documentation: `README_UPDATE.md`, `docs/REPRODUCIBILITY.md`, `datasets/README.md`, `configs/baselines/README.md`, `results/README.md`, `CHANGELOG.md`, `GITIGNORE_ADDITIONS.txt`, `INSTALL_WINDOWS.ps1`.

**Unchanged existing code:** `almdetr/model.py`, `almdetr/loss.py`, `almdetr/data.py`, `run.py`, training configurations, `README.md`, `requirements.txt`, `CITATION.cff`, existing CI.

## Validation performed

The eight new tests passed (`pytest`) in a local Python execution environment. All Python files compile. Tests covered geometry, single-class perfect and negative detection, normalized lesion categories, Holm correction, deterministic perturbation, and audit detection of cross-split duplicate image bytes. These **are not** full integration or GPU training tests. The exact existing repository model could not be cloned into this environment, so checkpoint export and robustness/effectiveness scripts were not executed here.

## Publication warning

No license was added because the code rights-holder has not chosen one. No restricted images, experimental outputs, or weights were fabricated. The largest unresolved blocker is official RT-DETR-L architectural and benchmarking parity. Run everything on your actual data and hardware before reporting empirical performance.
