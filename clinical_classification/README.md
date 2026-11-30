# Clinical classification

Model-agnostic clinical classification experiments for Imaging Mass Cytometry
(IMC). The package contains task construction, patient-grouped validation,
classifiers, fine-tuning orchestration, EDoctor, ABMIL experiments and result
analysis. It does **not** contain a foundation-model architecture, pretraining
script, checkpoint or weights.

ImmuVis is used as the worked example. Its code and weights remain in the
external ImmuVis repository.

## Projects

```text
src/clinical_benchmark/            frozen/fine-tuned neural benchmark
src/clinical_benchmark/classical/  shallow classifiers and handcrafted features
src/clinical_benchmark/analysis/   result plots and paired statistics
src/clinical_benchmark/results/    registry and summary code
src/edoctor/                       hierarchical clinical prediction
src/abmil/                         ABMIL classifier code
scripts/                           metadata, patch-cache and embedding preparation
configs/examples/                  runnable dummy-adapter examples
configs/thesis/                    fixed thesis reproduction configurations
slurm/                             experiment templates
tests/                             synthetic and unit-test fixtures
```

The mask and CellProfiler single-cell feature extraction used by the shallow
benchmark lives in `src/clinical_benchmark/classical/`. It is independent of a
foundation model. The separate `celltyping/` experiments from the ImmuVis
analysis repository are intentionally not included here.

The repository does not distribute clinical input tables, source images,
embeddings, checkpoints or generated experiment results.

## Installation

```bash
cd clinical_classification
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Comet logging is optional:

```bash
pip install -e ".[logging]"
```

PyTorch remains a core dependency because source-image and crop feature
extraction use tensor bags even in the classical benchmark.

The foundation-model package must be installed separately. For the ImmuVis
example, install the external ImmuVis checkout and its dependencies first.

## Foundation-model contract

Implement `FoundationModelAdapter` from
`clinical_benchmark.foundation_models.base`. The adapter owns everything that
differs between foundation models:

| Method | Responsibility |
| --- | --- |
| `load_runtime` | read architecture/data config and image roots |
| `load_model` | load the model architecture and weights |
| `embedding_dim` | return the crop-embedding width |
| `list_images` | map image stems to paths for a split and panel |
| `load_image` | load and preprocess one `C x H x W` image |
| `encode` | return differentiable `B x D` crop embeddings |
| `trainable_parameters` | expose parameters updated during fine-tuning |
| `cache_key` | identify the model/checkpoint/preprocessing in the cache |

The clinical runner owns patient bags, class filtering, grouped folds, heads,
losses, metrics, OOF predictions and paired comparisons. The adapter owns model
and data-format details.

Configure it in YAML:

```yaml
foundation_model:
  adapter: my_package.my_adapter:MyAdapter
  checkpoint: /path/to/model.pth
  config: /path/to/model_config.yaml
  embedding_dim: 768
  options:
    image_roots:
      train: /path/to/train
      test: /path/to/test
```

The adapter can be supplied as a dotted `package.module:ClassName` path. It
does not need to be installed in this repository.

## ImmuVis example

Copy [`examples/immuvis_adapter.py`](examples/immuvis_adapter.py) into the
external ImmuVis checkout, or add that checkout to `PYTHONPATH`, then use:

```yaml
foundation_model:
  adapter: immuvis_adapter:ImmuVisAdapter
  checkpoint: /path/to/ImmuVis-603-beta-768-ma1.pth
  config: /path/to/config.ImmuVis-603-beta-768-ma1.yaml
  embedding_dim: 768
  options:
    panel_config: /path/to/all_panels_config.yaml
    tokenizer_config: /path/to/all_markers_tokenizer.yaml
```

The adapter loads `MultiplexAutoencoder`, uses `MultiplexDataset` for source
images and returns the spatial mean of `encoder.encode(...)["output"]`. None of
those classes are copied into this repository.

For precomputed frozen embeddings, the adapter can expose an embedding
repository instead of loading source images. Use the metadata table layout
described below.

## Data contracts

### Clinical metadata

Each train/test metadata table contains one row per crop:

```text
dataset, feature, patient, img_path, feature_value,
coords0, coords1, embeddings_file, embedding_idx
```

`coords0`/`coords1` are used for source-image crop bags.
`embeddings_file`/`embedding_idx` are used for precomputed embeddings.

### Frozen embeddings

Store embeddings as `.npy` arrays and reference them from the metadata tables.
Each patient is represented as a bag of crop embeddings. Use the same patient
grouping across frozen, fine-tuned and classical arms.

### Source images

Live frozen and fine-tuned modes load source images through the adapter. The
adapter must apply the same preprocessing used to produce any precomputed
embeddings.

The raw-image thesis configuration uses:

```text
arcsinh -> Butterworth denoising -> percentile scaling
```

The source fine-tuning configurations operate on the already transformed
quantized patch cache. They intentionally set `preprocessing_func: null` and
`denoising_func: null` and retain percentile scaling only. Applying arcsinh
again to patch-cache inputs would double-transform the data.

## Running experiments

Dry run a configuration:

```bash
python -m clinical_benchmark --config CONFIG.yaml --dry-run
```

Frozen evaluation:

```bash
python -m clinical_benchmark --config CONFIG.yaml --mode frozen
```

Fine-tuning with an inner validation split:

```bash
python -m clinical_benchmark \
  --config CONFIG.yaml \
  --mode finetune \
  --inner-val-fraction 0.15
```

Classical and handcrafted benchmarks:

```bash
python -m clinical_benchmark.classical \
  --config CONFIG.yaml \
  --representations frozen handcrafted cell_masks single_cells \
  --pooling mean all_stats
```

EDoctor:

```bash
python -m edoctor --config CONFIG.yaml --mode frozen
```

ABMIL on precomputed bags:

```bash
python src/abmil/src/run_abmil.py \
  --model foundation_model \
  --train-meta data/foundation_model/train_meta_table.csv \
  --test-meta data/foundation_model/test_meta_table.csv \
  --output-dir results/abmil
```

Run `python -m clinical_benchmark --help`,
`python -m clinical_benchmark.classical --help`, and
`python -m edoctor --help` for the full option list.

## Smoke test

The built-in dummy adapter requires no foundation model:

```bash
python -m clinical_benchmark \
  --config configs/examples/clinical_benchmark_dummy.yaml \
  --dry-run
```

The clinical test suite uses the same dummy adapter:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  python -m unittest discover -s tests -v
```

## Outputs

Each benchmark writes:

```text
results/<run>/
  frozen/ or finetune/
    resolved_config.json
    run.log
    fold_metrics.csv
    <dataset>__<feature>/
      fold_0_history.csv
      oof_predictions.csv
      oof_summary.csv
```

The paired mode adds `paired_fold_comparison.csv` and
`paired_fold_summary.csv`.

## Thesis reproduction

The exact data, checkpoints, configurations and reporting rules are in
[`REPRODUCE_THESIS.md`](REPRODUCE_THESIS.md).
