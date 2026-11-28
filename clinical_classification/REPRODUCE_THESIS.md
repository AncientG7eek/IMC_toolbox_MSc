# Reproducing the thesis experiments

This guide maps the thesis chapters to the code in this repository. It is
separate from the generic plug-in guide because it fixes the external ImmuVis
checkpoints, metadata tables, folds and result tables used in the thesis.

The generic API and adapter contract are in [`README.md`](README.md).

## What is in the repository

- `clinical_benchmark`: frozen, fine-tuned and classical clinical experiments.
- `edoctor`: hierarchical clinical prediction.
- `clinical_benchmark/classical`: handcrafted crop-marker statistics,
  cell-mask features, CellProfiler single-cell features, shallow classifiers
  and gated ABMIL sensitivity.
- `clinical_benchmark/analysis`: aggregate plots and paired statistics.
- `configs/thesis`: fixed thesis configurations.
- `reproduction/expected`: small aggregate tables reported in the thesis.

The ImmuVis architecture, pretraining code and weights are external. The
original ImmuVis checkout is used to provide the foundation-model adapter.

## External inputs

Exact reproduction requires:

- Danenberg and Cords clinical tables and IMC images.
- The Jackson external-cohort table and images for the transfer experiments.
- The ImmuVisConv, ImmuVisSwin and ImmuVisViT checkpoints and architecture
  configurations.
- Precomputed crop embeddings and the corresponding metadata tables.
- The clinical profile tables and EDoctor schemas.

These inputs are large and are not committed. Keep them outside the package and
point the thesis YAML files at them.

## Setup

```bash
cd clinical_classification
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Install the external ImmuVis checkout and place the adapter example on the
import path:

```bash
cp examples/immuvis_adapter.py /path/to/external/immuvis/
export PYTHONPATH=/path/to/external/immuvis:$PWD/src
```

The thesis configs use:

```yaml
foundation_model:
  adapter: immuvis_adapter:ImmuVisAdapter
```

They retain the legacy `paths.checkpoint` and `paths.architecture_config`
fields, which the example adapter accepts.

## Chapter 4: imc-curator

The curator commands are documented in
[`../imc_curator/README.md`](../imc_curator/README.md). The thesis command
sequence is:

```bash
imc-curator init --source <URL-or-path> --name <cohort>
imc-curator inspect <cohort>
imc-curator populate <cohort>
imc-curator examine <cohort>
imc-curator extract <cohort>
imc-curator curate <cohort>
imc-curator finalize <cohort>
imc-curator preprocess
imc-curator adapt immuvis
imc-curator generate \
  --cohort <cohort> --feature <feature> --value <value> \
  --output <experiment.csv>
```

Review the inspection and curation manifests before finalisation.

## Chapter 5: frozen and fine-tuned comparison

Frozen baseline:

```bash
python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --mode frozen \
  --output-dir results/603_Conv_frozen
```

Fine-tuning with inner validation:

```bash
python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --mode finetune \
  --inner-val-fraction 0.15 \
  --output-dir results/603_Conv_finetune
```

The thesis marks the final fine-tuning and nine-patch comparison as pending in
the local result archive. Report them as pending unless the completed output
tables are supplied.

## Chapter 6: shallow-model benchmark

Frozen and handcrafted fixed-vector benchmark:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations frozen handcrafted \
  --pooling mean all_stats \
  --output-dir results/classical_603_Conv
```

Add `joined` when the combined representation is being evaluated:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations frozen handcrafted joined \
  --pooling mean all_stats \
  --output-dir results/classical_603_Conv_joined
```

The cell-mask and CellProfiler paths are available with:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations cell_masks single_cells \
  --cell-mask-dir /path/to/cell/masks \
  --single-cell-source /path/to/SingleCells.csv
```

The bag-level gated ABMIL sensitivity experiment is in
`clinical_benchmark/classical/abmil_bag_benchmark.py`.

## Chapter 7: EDoctor

Run the exploratory predicted-parent EDoctor suite:

```bash
python -m edoctor \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --mode frozen \
  --output-dir results/edoctor
```

The known-tissue and matched-control suite, plus the external Jackson
evaluation, are prepared in the Slurm templates:

```bash
bash slurm/submit_edoctor_suite.sh
bash slurm/submit_edoctor_zeroshot.sh
```

The thesis reports the exploratory predicted-parent suite as completed and the
matched known-tissue/ABMIL comparisons as pending. The external Jackson table
contains 279 patients and is a cross-cohort evaluation, not transfer to a new
tissue.

## Analysis and result presentation

Generate the backbone/head comparison plot and the input-representation
triplets:

```bash
python -m clinical_benchmark.analysis.plot_backbone_head_macro_f1
python -m clinical_benchmark.analysis.plot_input_triplets
python -m clinical_benchmark.analysis.input_representation_statistics
```

The small aggregate tables used to check the thesis tables are in
[`reproduction/expected/`](reproduction/expected/).

## Reporting rules

For every numerical result, record:

- software version and adapter identity;
- foundation-model checkpoint and architecture/config identity;
- dataset and clinical-feature definition;
- number of patients and class counts;
- outer and inner fold configuration;
- whether early stopping used inner or outer validation;
- crop size, patch cap, preprocessing and pooling;
- random seed;
- fold metrics and pooled out-of-fold metrics;
- failed and skipped configurations.

The thesis separates code-level reproducibility from data availability.
Missing large inputs, checkpoints or feature caches must be reported explicitly
and must not be replaced by unstated defaults.
