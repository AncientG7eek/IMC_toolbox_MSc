# Tested environment

The clinical classification suite was tested with the following environment on
2026-11-29.

## Python and numerical stack

| Package | Version |
| --- | --- |
| Python | 3.12.3 |
| PyTorch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| CUDA | 12.1 |
| NumPy | 2.2.6 |
| pandas | 2.3.1 |
| scikit-learn | 1.6.1 |
| SciPy | 1.16.1 |
| scikit-image | 0.25.2 |
| tifffile | 2025.6.11 |
| Comet ML | 3.57.3 |
| Matplotlib | 3.10.5 |

The curator suite was also tested with `tifffile` 2026.10.15 to ensure the
synthetic fixture writer is not tied to one `tifffile` release.

## External ImmuVis checkout

The external ImmuVis checkout is not redistributed. Record the exact commit used
for the thesis run:

```bash
git -C /path/to/immuvis rev-parse HEAD
```

The thesis used the external repository:

https://github.com/dav3794/multiplex-image-model

The local thesis checkout was not a Git repository, so the final commit hash
must be filled from the external source before publication.

## Reproduction commands

```bash
cd clinical_classification
pip install -e ".[dev]"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  python -m unittest discover -s tests -v
```

Comet was tested through the optional logging extra:

```bash
pip install -e ".[logging]"
```

The model-independent smoke test is:

```bash
PYTHONPATH=src python -m clinical_benchmark \
  --config configs/examples/clinical_benchmark_dummy.yaml \
  --dry-run
```
