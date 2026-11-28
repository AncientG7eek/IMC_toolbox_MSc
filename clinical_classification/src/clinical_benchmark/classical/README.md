# Classical clinical benchmarks

This package is intentionally separate from the neural frozen/fine-tuned
benchmark. It reuses the clinical tasks, patient grouping, class filtering,
folds, preprocessing rules, and metrics from `clinical_benchmark`, but does not
train or evaluate a neural head.

## What is compared

Feature representations:

- Frozen foundation-model crop embeddings, pooled with mean, median, maximum, standard
  deviation, 90th percentile, or combinations of those summaries.
- Joined mean foundation-model embeddings and patient-level handcrafted statistics.
- Per-crop handcrafted statistics for bag-level models such as ABMIL.
- Automatically extracted crop-marker statistics from source images:
  per-marker mean, median, standard deviation, 10th and 90th percentiles, plus
  the standard deviation of per-crop marker means. These are computed on the
  same preprocessed crops as the neural benchmark.
- Automatically extracted features from labelled TIFF/PNG cell masks: cell
  count and density, cell-area distributions, nearest-neighbour distances,
  local neighbourhood size, marker expression distributions, thresholded
  positive-cell fractions, positive-neighbour fractions, and pairwise
  marker-positive correlations.
- Optional patient-level cell features supplied as a CSV.
- Direct CellProfiler single-cell tables:
  - Danenberg `SingleCells.csv`, including `cellPhenotype`,
    region flags, marker intensities, area, and position.
  - Cords `*_Cells.csv`, mapped through its companion `*_Image.csv`,
    original panel order, and old-to-new full-image mapping.

Models:

- Training-fold class prior
- L2 logistic regression
- Elastic-net logistic regression
- Calibrated linear SVM
- Shrinkage LDA
- PCA followed by logistic regression
- PCA followed by RBF SVM
- ExtraTrees
- Random forest
- Histogram gradient boosting

Hyperparameters are tuned by default with inner `StratifiedGroupKFold` splits.
The outer folds are shared across all models and remain patient-disjoint.

To use existing cell masks, pass directories containing masks named with the
same stem as the corresponding source image:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations frozen handcrafted cell_masks \
  --cell-mask-dir "/raid_encrypted/immucan/IMC/immu-vis-other-ds/cords_nsclc_2023/raw/raw_Cell_masks/Cell masks"
```

Each mask must be a two-dimensional integer-labelled image with zero as
background. Masks are matched by filename stem, restricted to cells falling
inside each patient's existing crop bags, and cached after extraction.

Mask ZIP archives are also supported. The preparation stage streams TIFF
members whose filenames contain `mask` into:

```text
clinical_benchmark/classical/results/feature_cache/mask_archives/
```

There is no need to manually unzip the original paper archives. Filename
aliases such as `_CellMask`, `_Probabilitiescells_mask`, and `_FullStack` are
normalized when matching images through the old-path mapping.

Segmented objects smaller than 10 pixels are discarded by default because
they are usually segmentation fragments rather than cells. Adjust this with:

```bash
--cell-min-area 20
```

When current metadata image names differ from the old mask filenames, provide
the filename mapping CSV:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --dataset danenberg \
  --representations cell_masks \
  --cell-mask-dir "/raid_encrypted/immucan/IMC/immu-vis-other-ds/danenberg_breast/MBTMEIMCPublic/Images" \
  --cell-mask-map "/raid_encrypted/immucan/IMC/immu-vis-other-ds/full_images_list_20122025_mapping_to_full_dir.csv"
```

The mapper detects source/new image paths, old mask paths, and columns named
like `mask`, `image`, `filename`, `new_path`, or `old_path`. It also recognizes
the common `_CellMask.tiff` suffix when deriving a mask name.

True named cell types are not assigned automatically because that also needs a
cell-phenotyping definition or reference labels. If you already have those
features, supply them as a wide CSV:

```text
sample_id,CD3_positive_fraction,CD8_Tcell_fraction,tumor_immune_neighbour_score
demo:patient:p1,0.21,0.08,1.7
```

Alternatively, use `dataset` and `patient` columns instead of `sample_id`.
All remaining numeric columns are treated as features.

## Single-cell tables

Single-cell CSVs can replace image-based mask processing:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations frozen handcrafted single_cells \
  --single-cell-source "/path/to/danenberg/SingleCells.csv" \
  --single-cell-source "/path/to/cords/raw/cp_csv" \
  --single-cell-panel "/path/to/cords/raw/cp_csv/panel.csv" \
  --single-cell-image-map "/path/to/full_image_mapping.csv" \
  --feature-cache-dir clinical_benchmark/classical/results/feature_cache \
  --prepare-features-only
```

The Danenberg adapter groups cells by `metabric_id` and uses
`cellPhenotype`, region flags, marker intensities, coordinates, and cell
area. The cords adapter:

- Joins `*_Cells.csv` to `*_Image.csv` by `ImageNumber`.
- Converts `Metadata_acname` and `FileName_FullStack` into the old
  `acNNN.ome.tiff` identifier.
- Uses the full-image mapping CSV to reach the current image path.
- Maps CellProfiler `c1..c43` intensities to markers using unique
  `Metal Tag` order in `panel.csv`.
- Restricts cells to the clinical benchmark crop coordinates.

The resulting patient features include cell-phenotype proportions,
marker-expression summaries, marker-positive fractions, marker
co-expression, area/density, and spatial-neighbour statistics.

## Joined and per-crop handcrafted features

The fixed-vector `joined` representation concatenates:

```text
mean crop embedding
+ patient-level handcrafted marker statistics
```

It is exposed to fixed-vector classifiers as:

```text
603_Conv | frozen_embeddings_handcrafted | mean | <model>
```

The `crop_instances` representation preserves one handcrafted feature vector
per crop instead of aggregating across the patient bag. It is not used by the
fixed-vector classifiers. It is intended for gated ABMIL.

Prepare both representations with:

```bash
--representations handcrafted single_cells crop_instances
```

Run gated ABMIL on embedding, handcrafted crop, and joined crop bags:

```bash
python -m clinical_benchmark.classical.abmil_bag_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --output-dir clinical_benchmark/classical/results/full/603_Conv_abmil_sources \
  --experiment-name 603_Conv_abmil_sources \
  --feature-cache-dir clinical_benchmark/classical/results/feature_cache \
  --representations embedding crop_handcrafted joined \
  --device cuda
```

This runner uses the same patient-grouped folds and train-fold normalization
for all three bag representations.

## Two-stage Slurm pipeline

Source-derived features can be extracted once and reused by every encoder:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations handcrafted cell_masks \
  --cell-mask-dir "/path/to/cell/masks" \
  --cell-mask-map "/path/to/mask_mapping.csv" \
  --feature-cache-dir clinical_benchmark/classical/results/feature_cache \
  --prepare-features-only
```

This stage validates that every requested dataset has a cached
handcrafted/cell-mask table. It exits nonzero if any requested table is
missing.

The model stage reads those tables without loading source images or scanning
cell-mask directories:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --representations frozen handcrafted cell_masks \
  --cell-mask-dir "/path/to/cell/masks" \
  --cell-mask-map "/path/to/mask_mapping.csv" \
  --feature-cache-dir clinical_benchmark/classical/results/feature_cache \
  --require-feature-cache
```

`--require-feature-cache` fails before model fitting if a requested cached
table is unavailable. The cache key is based on the source bags,
preprocessing, panel/tokenizer, and mask configuration, so compatible encoder
configs can use the same cache.

The repository launchers implement this with a Slurm success dependency:

```bash
/home/kacpie/scripts/submit_clinical_classical_pipeline.sh
```

The submitter starts `clinical_classical_prepare.sh` first, then submits
`clinical_classical_models.sh` with `--dependency=afterok:<prepare-job-id>`.
The model array will not run if feature preparation fails.

To prioritize two existing jobs and run the classical pipeline after both
reach any terminal state, submit the dependency gate:

```bash
/home/kacpie/scripts/submit_clinical_classical_after_ft603.sh
```

The gate uses `afterany` rather than `afterok`, so failure or cancellation of
the prerequisite jobs still releases it. When it starts, it repeatedly checks
QOS capacity and submits the three pipeline jobs only when all can fit within
the four-submission limit.

## Run

```bash
cd clinical_classification

python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --output-dir clinical_benchmark/classical/results/603_Conv
```

Restrict a development run:

```bash
python -m clinical_benchmark.classical \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --dataset danenberg \
  --feature ERStatus \
  --models prior logistic_l2 linear_svm \
  --pooling mean \
  --representations frozen \
  --no-tune \
  --n-jobs 4
```

The main output is:

```text
benchmark_table.csv
```

It contains one row per dataset, clinical feature, representation, pooling
scheme, and model. Fold metrics are summarized as `mean_*` and `*_std`, while
out-of-fold metrics are prefixed with `oof_`.

The runner also writes an experiment layout directly consumable by
`clinical_benchmark/results/experiment_summary.py`:

```text
experiment_results/
└── <experiment-name>/
    ├── frozen_embeddings__mean/
    │   └── fold_metrics.csv
    ├── handcrafted_crop__source/
    │   └── fold_metrics.csv
    └── cell_masks__source/
        └── fold_metrics.csv
```

By default it invokes the existing summarizer and produces:

- `experiment_registry.csv`
- `experiment_aggregate_summary.csv`
- `backbone_aggregate_summary.csv`
- `backbone_head_aggregate_summary.csv`

Use `--no-build-experiment-registry` to skip the compatible layout and summary
generation.

Additional outputs:

- `fold_metrics.csv`: raw metrics for every outer fold
- `oof_predictions.csv`: patient-level out-of-fold probabilities
- `feature_manifest.csv`: representation dimensions and handcrafted names
- `skipped_runs.csv`: models or representations that could not run
- `run_metadata.json`: model grids, versions, settings, and warnings

## Marker preprocessing statistics

`configs/marker_ds_stats.csv` is not used as a classical feature table. It is
loaded as panel metadata and can only normalize each image channel through
`normalization_func: zscore_ds`.

The current benchmark configs set:

```yaml
normalization_func: null
```

Therefore the marker mean/std lookup is loaded but not applied. Handcrafted
crop features calculate their marker statistics on the fly from the
preprocessed crop pixels. Cell-mask features calculate marker statistics from
cell-labelled pixels on the fly. Setting `normalization_func: zscore_ds` would
use the dataset/marker mean and standard deviation from
`marker_ds_stats.csv` before either feature extractor runs.
