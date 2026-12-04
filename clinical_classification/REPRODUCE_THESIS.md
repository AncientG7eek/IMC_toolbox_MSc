# Reproducing the thesis experiments

This guide maps the thesis chapters to the code in this repository. It is
separate from the generic plug-in guide because it fixes the external ImmuVis
checkpoints, metadata tables, folds and result tables used in the thesis.
It targets version 0.1.0; the cited repository commit identifies the submitted
snapshot.

The generic API and adapter contract are in [`README.md`](README.md).

## What is in the repository

- `clinical_benchmark`: frozen, fine-tuned and classical clinical experiments.
- `edoctor`: hierarchical clinical prediction.
- `clinical_benchmark/classical`: handcrafted crop-marker statistics,
  cell-mask features, CellProfiler single-cell features, shallow classifiers
  and gated ABMIL sensitivity.
- `clinical_benchmark/analysis`: aggregate plots and paired statistics.
- `configs/thesis`: fixed thesis configurations.
- `tests`: synthetic fixtures and unit tests only; thesis outputs are not
  committed.

The ImmuVis architecture, pretraining code and weights are external. The
original ImmuVis checkout is used to provide the foundation-model adapter.

## External inputs

Exact reproduction requires:

- Danenberg and Cords clinical tables and IMC images, obtained under their
  original access conditions.
- The Jackson external-cohort table and images for the transfer experiments.
- The ImmuVisConv, ImmuVisSwin and ImmuVisViT checkpoints and architecture
  configurations.
- Precomputed crop embeddings and the corresponding metadata tables.
- The clinical profile tables and EDoctor schemas.

These inputs are large and are not committed. Keep them outside the package and
point the thesis YAML files at them.

## Dataset acquisition

Download the datasets from the original records and follow their access and
redistribution terms:

| Dataset | Public record | Used for |
| --- | --- | --- |
| Danenberg et al. | https://doi.org/10.5281/zenodo.5850952 | Breast tasks and internal training |
| Cords et al. | https://doi.org/10.5281/zenodo.7383627 | Lung tasks and internal training |
| Jackson et al. | https://doi.org/10.5281/zenodo.20621983 | External breast evaluation |

The metadata and image filenames must match the contracts below. Record the
number of patients, class counts, downloaded version and checksum in the run
manifest before training. Do not substitute a newer dataset release without
recording that change.

The external ImmuVis code is:

```text
https://github.com/dav3794/multiplex-image-model
```

The local thesis checkout was not a Git repository. Record the commit used for
the final run:

```bash
git -C "$IMMUVIS_ROOT" rev-parse HEAD
```

Record checkpoint checksums before training:

```bash
sha256sum "$IMMUVIS_MODEL_ROOT"/ImmuVis-*.pth
sha256sum "$IMMUVIS_MODEL_ROOT"/config.ImmuVis-*.yaml
```

## Metadata and directory layout

Crop metadata tables contain one row per crop:

```text
dataset, feature, patient, img_path, feature_value,
coords0, coords1, embeddings_file, embedding_idx
```

Example row:

```csv
danenberg,Grade,PD-66,image_001.tiff,low,"(0, 0)","(128, 128)",,
```

The expected roots are:

```text
$IMMUVIS_ROOT/
  configs/
  multiplex_model/

$IMMUVIS_MODEL_ROOT/
  ImmuVis-*.pth
  config.ImmuVis-*.yaml

$IMMUVIS_METADATA_ROOT/
  ImmuVis-603/...
  ImmuViT-610/...
  ImmuSwin-614/...
  ImmuVis-603_jackson/...

$IMMUVIS_PATCH_CACHE/
  train_meta_table.csv
  test_meta_table.csv
  patch_panel_config.yaml
  train/
  test/

$IMMUVIS_OUTPUT_ROOT/
  ...
```

## Setup

```bash
cd clinical_classification
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Copy the thesis environment template and replace the roots:

```bash
cp configs/thesis/env.example configs/thesis/env.local
${EDITOR:-nano} configs/thesis/env.local
set -a
source configs/thesis/env.local
set +a
```

Install the external ImmuVis checkout and place the adapter example on the
import path:

```bash
cp examples/immuvis_adapter.py "$IMMUVIS_ROOT"/
export PYTHONPATH="$IMMUVIS_ROOT:$PWD/src"
```

The thesis configs use:

```yaml
foundation_model:
  adapter: immuvis_adapter:ImmuVisAdapter
```

They retain the legacy `paths.checkpoint` and `paths.architecture_config`
fields, which the example adapter accepts. Comet logging is enabled in the
thesis configs. Add `--no-comet` for a run without Comet credentials.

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
imc-curator preprocess <cohort>
imc-curator curate <cohort>
imc-curator finalize <cohort>
imc-curator adapt immuvis
imc-curator generate \
  --cohort <cohort> --feature <feature> --value <value> \
  --output <experiment.csv>
```

Review the inspection and curation manifests before finalisation.

## Chapter 5: frozen and fine-tuned comparison

Build the quantized patch cache once from the raw-image base configuration:

```bash
python scripts/build_quantized_patch_cache.py \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --output-dir "$IMMUVIS_PATCH_CACHE"
```

The output contains `train_meta_table.csv`, `test_meta_table.csv`,
`patch_panel_config.yaml`, `manifest.json` and `train/`/`test/` patch TIFFs.

To rebuild precomputed embeddings rather than reuse the thesis archive:

```bash
python scripts/extract_clinical_embeddings.py \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --dataset danenberg \
  --model-name ImmuVis-603-beta-768-ma1 \
  --output-dir "$IMMUVIS_DATA_ROOT/embeddings/ImmuVis-603_danenberg"
```

Repeat the extraction for each dataset and checkpoint used in the thesis.

The completed all-patch frozen baseline uses the base configuration:

```bash
python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --mode frozen \
  --no-comet \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/603_Conv_frozen"
```

The completed nine-crop fine-tuning experiment uses five folds, at most nine
central crops per source image, inner validation fraction 0.15 and 30 epochs:

```bash
python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_src_finetune.yaml \
  --mode finetune \
  --no-comet \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/603_Conv_finetune_nine_patch"
```

The completed full-crop five-fold fine-tuning experiment uses the same patch
cache without the nine-crop cap:

```bash
python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_src_fullcrop_finetune.yaml \
  --mode finetune \
  --no-comet \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/603_Conv_finetune_full_crop"
```

The fine-tuning and nine-crop comparisons are complete. The raw experiment
outputs are not distributed in this repository; the commands above regenerate
them. The preprocessed patch cache already has arcsinh and Butterworth applied,
so the fine-tuning configurations disable both and retain percentile scaling
only.

The completed statistical and plotting analyses use the following scripts:

```bash
python src/clinical_benchmark/results/analyze_limited_results.py \
  --finetune-root "$IMMUVIS_OUTPUT_ROOT/603_Conv_finetune_src_9crop_5fold_30ep" \
  --frozen-root "$IMMUVIS_OUTPUT_ROOT/603_Conv_frozen_src_9crop_5fold" \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/analysis_limited"

python src/clinical_benchmark/results/analyze_crop_effect.py \
  --nine-root "$IMMUVIS_OUTPUT_ROOT/603_Conv_frozen_src_9crop_5fold" \
  --full-root "$IMMUVIS_OUTPUT_ROOT/603_Conv_frozen_src_fullcrop_5fold" \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/analysis_crop_effect"

python src/clinical_benchmark/results/analyze_backbone_folds.py \
  --results-root "$IMMUVIS_OUTPUT_ROOT" \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/analysis_backbone_folds"

python src/clinical_benchmark/results/plot_training_curves.py \
  --finetune-root "$IMMUVIS_OUTPUT_ROOT/603_Conv_finetune_src_9crop_5fold_30ep" \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/analysis_training_curves"

python src/clinical_benchmark/results/analyze_grade_factorial.py \
  --frozen-nine "$IMMUVIS_OUTPUT_ROOT/603_Conv_frozen_src_9crop_5fold/gated_abmil/frozen/danenberg__Grade" \
  --fine-nine "$IMMUVIS_OUTPUT_ROOT/603_Conv_finetune_src_9crop_5fold_30ep/danenberg/finetune/danenberg__Grade" \
  --frozen-full "$IMMUVIS_OUTPUT_ROOT/603_Conv_frozen_src_fullcrop_5fold/gated_abmil/frozen/danenberg__Grade" \
  --fine-full "$IMMUVIS_OUTPUT_ROOT/603_Conv_finetune_src_fullcrop_5fold/danenberg_Grade/finetune/danenberg__Grade" \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/analysis_grade_factorial"
```

## Chapter 6: shallow-model benchmark

Frozen and handcrafted fixed-vector benchmark:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations frozen handcrafted \
  --pooling mean all_stats \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/classical_603_Conv"
```

Add `joined` when the combined representation is being evaluated:

```bash
TRIPLET_ROOT="$IMMUVIS_OUTPUT_ROOT/classical_input_triplets"

python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations frozen handcrafted joined \
  --pooling mean \
  --output-dir "$TRIPLET_ROOT"

python -m clinical_benchmark.analysis.plot_input_triplets \
  --fold-metrics "$TRIPLET_ROOT/fold_metrics.csv" \
  --output "$TRIPLET_ROOT/input_triplets_logistic_l2.png"

python -m clinical_benchmark.analysis.input_representation_statistics \
  --fold-metrics "$TRIPLET_ROOT/fold_metrics.csv" \
  --output "$TRIPLET_ROOT/input_triplets_logistic_l2_statistics.csv"
```

This is the canonical controlled three-input sequence. The benchmark command
writes `fold_metrics.csv`, and both analysis commands consume that exact file.

The cell-mask and CellProfiler paths are available with:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations cell_masks single_cells \
  --cell-mask-dir /path/to/cell/masks \
  --single-cell-source /path/to/SingleCells.csv \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/classical_cell_features"
```

The bag-level gated ABMIL sensitivity experiment is in
`clinical_benchmark/classical/abmil_bag_benchmark.py`.

## Chapter 7: EDoctor

Run the exploratory predicted-parent EDoctor suite:

```bash
python -m edoctor \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --mode frozen \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/edoctor"
```

The known-tissue and matched-control suite, plus the external Jackson
evaluation, are prepared in the Slurm templates:

```bash
bash slurm/submit_edoctor_suite.sh
bash slurm/submit_edoctor_zeroshot.sh
```

The exploratory predicted-parent suite, matched known-tissue/ABMIL controls and
Jackson cross-cohort evaluation are complete. The external Jackson table
contains 279 patients and is a cross-cohort evaluation, not transfer to a new
tissue.

The completed disease-level and exact-path analysis is:

```bash
python -m edoctor.analyze_paths \
  --internal-suite "$IMMUVIS_OUTPUT_ROOT/edoctor_suite" \
  --control-suite "$IMMUVIS_OUTPUT_ROOT/edoctor_grade_control_aligned" \
  --external-suite "$IMMUVIS_OUTPUT_ROOT/edoctor_crossdomain" \
  --output-dir "$IMMUVIS_OUTPUT_ROOT/edoctor_full_matrix_analysis"
```

This writes `path_metrics.csv` with patient-level disease Macro-F1, tissue
accuracy and exact tissue-disease-Grade path accuracy, plus
`disease_and_path_metrics.png`.

## Analysis and result presentation

Generate the backbone/head comparison plot and the input-representation
triplets:

```bash
TRIPLET_ROOT="$IMMUVIS_OUTPUT_ROOT/classical_input_triplets"

python -m clinical_benchmark.analysis.plot_backbone_head_macro_f1 \
  --classical-input "$IMMUVIS_OUTPUT_ROOT/classical_603_Conv" \
  --neural-input "$IMMUVIS_OUTPUT_ROOT/603_Conv_frozen" \
  --output "$IMMUVIS_OUTPUT_ROOT/analysis/backbone_head_macro_f1.png"

python -m clinical_benchmark.analysis.plot_input_triplets \
  --fold-metrics "$TRIPLET_ROOT/fold_metrics.csv" \
  --output "$TRIPLET_ROOT/input_triplets_logistic_l2.png"

python -m clinical_benchmark.analysis.input_representation_statistics \
  --fold-metrics "$TRIPLET_ROOT/fold_metrics.csv" \
  --output "$TRIPLET_ROOT/input_triplets_logistic_l2_statistics.csv"
```

## Expected output schema

```text
$IMMUVIS_OUTPUT_ROOT/<run>/
  frozen/ or finetune/
    resolved_config.json
    run.log
    fold_metrics.csv
    <dataset>__<feature>/
      fold_0_history.csv
      oof_predictions.csv
      oof_summary.csv
```

The paired mode also writes `paired_fold_comparison.csv` and
`paired_fold_summary.csv`. Comet logging is optional. The thesis configs enable
it, but every command above can be run with `--no-comet` when no credentials
are available.

## Creating a public repository

Create the public repository from the current source tree rather than pushing
the large private development history:

```bash
rsync -a \
  --exclude .git \
  --exclude __pycache__ \
  --exclude '*.pyc' \
  --exclude build \
  --exclude dist \
  ./ /path/to/clean/public/checkout/
```

Review `git status --ignored` in the clean checkout before the first commit.
Never place downloaded images, embeddings, checkpoints, clinical tables or
experiment outputs under the public source tree.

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
