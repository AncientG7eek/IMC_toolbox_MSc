# Clinical benchmark: components and prediction flow

## Short answer

`clinical_benchmark` is a downstream evaluation package for pretrained
foundation-model encoders. It does not train the foundation model from scratch
and it is not a deployed clinical inference service. In this thesis, ImmuVis is
the plugged foundation model; the same code supports other adapters. It turns
clinical metadata plus multiplex images or
precomputed crop embeddings into patient-level classification tasks, evaluates
them with cross-validation, and compares two approaches:

1. **Frozen:** keep the encoder fixed and train only a patient-level
   classification head on crop embeddings.
2. **Fine-tuned:** start from the pretrained encoder and jointly train the
   encoder and classification head on image crops.

The two modes share the same patient bags, labels, class filtering, folds, heads,
losses, and metrics. The intended scientific comparison is therefore: how much
does adapting the pretrained representation to the clinical endpoint help,
relative to using it as a fixed feature extractor?

A prediction is made for one patient. All metadata-defined patches from all of
that patient's images form a "bag"; the patch embeddings are attention-pooled
or mean-pooled, and the classifier returns a binary logit or multiclass logits.
This is a research patient-level prediction, not a diagnosis.

## Where the code lives

| Component | Responsibility |
| --- | --- |
| `__main__.py` | Makes `python -m clinical_benchmark` call the CLI. |
| `cli.py` | Parses arguments, loads and overrides YAML configuration, loads tasks, prints a dry run, and dispatches frozen/fine-tuned/both modes. |
| `config.py` | Defines and validates `BenchmarkConfig`, resolves relative paths, and separates data, head, optimization, validation, Comet, and cache settings. |
| `data.py` | Converts metadata rows into one crop bag per image; implements precomputed, in-memory, and pixel-crop datasets; loads full images; performs crop extraction and embedding z-scoring. |
| `engine.py` | Owns device/seed setup, model and runtime loading, head-only training, end-to-end fine-tuning, per-fold evaluation, OOF aggregation, metrics, predictions, and frozen-versus-fine-tuned comparison. |
| `heads.py` | Defines masked-mean-plus-MLP and the paper's multi-head gated ABMIL classifier. |
| `metrics.py` | Defines binary/multiclass losses, logits-to-probability conversion, prediction thresholds, and accuracy/macro-F1/AUC/average-precision metrics. |
| `embedding_cache.py` | Stores live-frozen crop embeddings in content-addressed NPZ files with size warnings and a hard save limit. |
| `comet_logging.py` | Optional Comet logging with secret redaction; failures are contained so they do not invalidate the benchmark. |
| `__init__.py` | Exposes the main configuration/data classes and intentionally imports Comet before PyTorch/scikit-learn. |
| `results/` | Saved configurations, logs, fold metrics, histories, and OOF predictions from completed runs. |

The benchmark also depends on an external foundation-model adapter:

- `foundation_models/base.py`: the adapter contract for model loading,
  preprocessing, image loading and encoding.
- `foundation_models/registry.py`: dotted-path adapter loading.
- `examples/immuvis_adapter.py`: an ImmuVis bridge for an external installation.
- `abmil.models.ABMIL.gated_abmil.GatedABMIL`: the paper's gated ABMIL
  implementation.
- `configs/examples/` and `configs/thesis/`: generic and reproduction
  configurations.
- The external foundation-model package provides dataset marker lists, image
  roots, clipping limits, and marker-to-channel-ID mapping.

## The working-code dependency graph

```text
python -m clinical_benchmark --config CONFIG --mode frozen|finetune|both
        |
        v
     cli.main
        |
        +--> BenchmarkConfig.load
        |       +--> resolve checkpoint, architecture, panel, tokenizer,
        |       |    metadata, output, and cache paths
        |       +--> parse head, optimization, validation, and data settings
        |
        +--> load_tasks
        |       +--> concatenate train/test metadata
        |       +--> group metadata rows by image
        |       +--> filter rare classes
        |       +--> deduplicate crops and create BagRecord objects
        |       +--> create one BenchmarkTask per dataset/feature pair
        |
        +--> run_benchmark(mode="frozen" or "finetune")
        |       +--> create outer patient-grouped stratified folds
        |       +--> train and evaluate a fresh head/model for each fold
        |       +--> save fold histories and metrics
        |       +--> stitch fold predictions into OOF predictions
        |
        +--> run_both_modes (only for mode="both")
                +--> run frozen and fine-tuned arms
                +--> pair metrics by dataset, feature, and fold
                +--> compute fine-tuned minus frozen deltas
                +--> compute descriptive bootstrap intervals and sign-flip p-values
```

## Configuration

`BenchmarkConfig` is the contract between YAML and the engine. Its important
groups are:

- `foundation_model.adapter`: dotted path to the user-provided adapter.
- `foundation_model.checkpoint` and `foundation_model.config`: external model
  weights and architecture/data configuration.
- Legacy `paths.checkpoint` and `paths.architecture_config` are still accepted
  by the ImmuVis example adapter.
- `paths.train_meta` and `paths.test_meta`: patch rows with patient-level labels
  tables.
- Adapter options may provide the panel configuration and tokenizer mapping.
- `data.datasets` and `data.features`: cross-product of tasks to construct.
- `data.label_column`: clinical label column, defaulting to `feature_value`
  and falling back to `value` if the configured column is absent.
- `data.patient_column`: patient identifier used for bag construction and
  grouped cross-validation.
- `data.crop_size` and `data.enforce_crop_size`: expected crop dimensions.
- `data.min_class_fraction`: minimum image frequency for retaining a class.
- `data.normalization`: `none` or `cv_train` z-scoring.
- `data.frozen_source`: `precomputed` paper embeddings or `live` embeddings
  computed from source images with the loaded encoder.
- `data.max_crops_per_image`: optional cap on crops per image.
- `data.image_data_config`: file extension and preprocessing operations for
  source-image modes.
- `head`: `logistic_regression`, `gated_abmil`, or `linear`, plus hidden width,
  number of attention heads, dropout, logistic-regression regularization, and
  optional classifier hidden dimensions.
- `optimization`: head/encoder learning rates, weight decay, freeze duration,
  precision, optimizer, gradient checkpointing and clipping, and checkpoint
  strictness.
- `validation.inner_val_fraction`: fraction of each outer training fold used
  only for model selection.
- `embedding_cache`: cache enablement, path, warning limit, and stop limit.
- `comet`: optional experiment tracking.

The CLI can override most commonly varied values without editing YAML. It also
supports `--dry-run`, which constructs and prints tasks and class counts
without training.

The thesis reproduction configurations are:

- `configs/clinical_benchmark_603_Conv.yaml`: ConvNeXt-based ImmuVis.
- `configs/clinical_benchmark_610_ViT.yaml`: ViT-based ImmuViT.
- `configs/clinical_benchmark_614_Swin.yaml`: Swin-based ImmuSwin.

All three use the same clinical datasets and feature list:

- datasets: `danenberg`, `cords`
- features: `Grade`, `Relapse`, `DX.name`, `ERStatus`, `ERBB2_pos`, `PAM50`

Only nonempty dataset/feature combinations become tasks.

## How metadata becomes a patient-level task

### Required metadata

The pooled metadata must contain:

- `dataset`
- `feature`
- `patient`
- `patient`
- `img_path`
- the configured clinical label column

Precomputed frozen embeddings additionally require:

- `embeddings_file`
- `embedding_idx`

Source-image modes require crop coordinates:

- `coords0`
- `coords1`

Image paths are resolved through whichever of `image_paths`, `image_path`, or
`full_image_path` is present. Image modes ultimately obtain the image through
the adapter's `list_images` and `load_image` methods, keyed by split and image
stem.

### Train and test tables are pooled

The code concatenates `train_meta` and `test_meta` and assigns an internal
`_split` value of `train` or `test`. The split is then used to locate the image
under the corresponding panel root.

The clinical evaluation does **not** preserve these tables as a separate
external train/test holdout. Outer evaluation is random stratified
cross-validation over the pooled images. Consequently, `test_meta` is not an
untouched clinical test set in this package. Any patient- or center-level
external validation would need to be added separately.

### One patient is one bag

Rows are grouped by `patient`. A patient can contribute patches from multiple
images. All rows for a patient must agree on the clinical label. Each crop
retains its source `img_path` and train/test image location.

For each patient, crop references are deduplicated by source image plus:

- source-image mode uses `(coords0, coords1)`.
- precomputed mode deduplicates by
  `(embeddings_file, embedding_idx)` when coordinates are absent.

The resulting `BagRecord` stores:

```text
sample_id, dataset, patient ID, integer label, original label string,
crop references with source image/split/coordinates
```

`BenchmarkTask` stores all patient bags, the sorted class names, a compact
integer-label array, and patient IDs aligned with the bags.

### Class filtering and folds

Class frequency is calculated over images, not metadata rows, because one
image can contribute many crop rows. Classes below
`data.min_class_fraction` are removed. Class names are sorted alphabetically
and converted to integer indices.

Folds are `StratifiedGroupKFold` splits with the patient ID as the grouping
variable. This guarantees that all images and patches from one patient stay in
the same fold. If stratified grouped folds are not possible, the code uses a
patient-grouped 90/10 split.

The same task definition and fold seed are used in both modes, which is what
makes the per-fold comparison paired.

## Images, markers, crops, and preprocessing

### Channel identity

The external adapter owns marker/channel metadata. The ImmuVis example converts
the panel marker list into channel IDs and passes them to the encoder because
ImmuVis uses marker-conditioned hyperkernel weights. Channel ordering therefore
matters: the image channels and `channel_ids` must remain aligned.

### Source-image preprocessing

The full image is read as TIFF or NPY and passed through the configured
operation pipeline. In the supplied clinical configurations the order is:

```text
transform -> arcsinh preprocessing -> Butterworth denoising
          -> percentile clipping/scaling
```

The preprocessing converts raw source images to the same arcsinh space used to
produce the stored patch embeddings. Percentile scaling uses the
dataset-specific clip limit from `all_panels_config.yaml`. Precomputed frozen
mode uses the stored embeddings directly and does not apply preprocessing
again.

### Cropping

`ImageBagStore` creates one index for train images and one for test images.
Each image is keyed by `(split, image stem)`. Duplicate stems within a split
are rejected.

`ImageBagDataset` then:

1. loads the full preprocessed image and channel IDs;
2. reads each metadata crop rectangle;
3. validates that the rectangle is inside the image;
4. applies `tensor_crop`;
5. stacks all crops into a `C x H x W` tensor per crop and a bag of crops.

The bounding conventions are interpreted as:

```text
top, left = coords0
bottom, right = coords1
height = bottom - top
width = right - left
```

## The encoder interface

The adapter's `load_model` returns a standard `torch.nn.Module`. The clinical
runner uses `adapter.encode(model, images, channel_ids)` to obtain `B x D` crop
embeddings. Fine-tuning updates the parameters returned by
`adapter.trainable_parameters(model)`.

Crop inference is:

```text
images [B, C, H, W], optional channel_ids [B, C]
        -> adapter.encode(model, images, channel_ids)
        -> one D-dimensional vector per crop
```

The crops for one patient's images form a variable-length sequence:

```text
crop embeddings [num_crops, latent_dim]
```

Different patients have different patch counts, so batches are padded to the
largest bag. The padding mask uses `True` for padded positions.

## The classification heads

### Mean-pooled linear head

Despite the configuration name `linear`, this path supports an optional MLP:

```text
crop embeddings -> mask-aware mean over crops -> optional ReLU/MLP -> logits
```

It is a simple baseline that treats all crops with equal weight.

### Paper gated ABMIL head

The package imports the paper's `GatedABMIL` implementation rather than
reimplementing it. For crop embeddings `x`:

```text
V(x) = tanh(linear(x))
U(x) = sigmoid(linear(x))
H(x) = V(x) * U(x)
attention = softmax(H(x) weighted by a learned projection), over crops
pooled[head] = attention[head] * x
pooled = concatenation of all attention-head outputs
logits = classifier(pooled)
```

Padded crops receive a very large negative attention score and therefore
receive approximately zero weight. The default supplied configuration uses:

- 8 attention heads
- hidden attention width 256
- dropout 0
- a single linear output layer

For binary tasks, the output has one logit. For multiclass tasks, it has one
logit per class.

### Logistic-regression probe

`head.type: logistic_regression` pools all patch embeddings to one patient
vector and fits scikit-learn `LogisticRegression`. Standardization is fit on
the training patients only. This is the probe used for the main clinical table
in the preprint; ABMIL is the appendix comparison. The logistic probe is
supported only in frozen mode because it is not an encoder-fine-tuning head.

## Frozen mode

Frozen mode trains only the classification head. There are two input sources.

### Frozen with precomputed embeddings

`FrozenBagDataset` memory-maps an NPY array and indexes the embedding specified
by each crop's `embeddings_file` and `embedding_idx`.

The loader accepts embeddings with several spatial forms by reducing them:

- 4D: mean over the final two spatial dimensions
- 3D: mean over the final dimension
- higher-dimensional fallback: spatial flatten and mean

It then produces a `[num_crops, embedding_dim]` bag.

No ImmuVis model is loaded in this path. This is the path intended for checking
the published paper embeddings and numbers.

### Frozen with live embeddings

With `data.frozen_source: live`, the pretrained encoder is loaded once per
task and used under `eval()` and `torch.no_grad()` to create one embedding bag
per image. Those bags are held in memory or read from the NPZ cache.

The encoder is never updated in frozen mode. Computing embeddings over the
whole task before fold training does not leak labels, although preprocessing
statistics must still be fit only on the training portion.

The cache key covers:

- checkpoint path, size, and modification time
- encoder, tokenizer, and image-data configurations
- panel configuration, including marker order and clipping/normalization settings
- dataset
- exact image sample IDs and crop coordinates

Changing any of those invalidates the cache entry.

### Frozen head training for each outer fold

For each outer fold:

1. Optionally split its training images into fit and inner-validation sets.
2. If normalization is `cv_train`, compute per-embedding-dimension mean and
   standard deviation from fit-only crop embeddings.
3. Apply that normalization to training, monitoring, and evaluation bags.
4. Create a fresh classification head.
5. Optimize it with Adam at `head_lr`.
6. Use binary BCE-with-logits or multiclass cross-entropy.
7. Monitor validation loss after every epoch.
8. Restore the epoch with the best monitoring loss.
9. Predict the held-out outer evaluation fold once.

The head optimizer currently uses Adam without an explicit weight-decay term.
The encoder weight-decay setting is relevant to fine-tuning, not frozen
head-only training.

## Fine-tuned mode

Fine-tuned mode uses source images rather than precomputed embeddings. Every
outer fold starts again from the original pretrained checkpoint and a fresh
head, so folds do not inherit weights from one another.

For each outer fold:

1. Split its train images into fit and optional inner-validation sets.
2. Load a fresh pretrained encoder and remove the decoder.
3. Run the initial encoder over fit images to calculate crop-embedding z-score
   statistics.
4. Build a fresh head.
5. Initially freeze encoder parameters for `freeze_encoder_epochs`.
6. Optimize the head with Adam at `head_lr`.
7. After the freeze period, unfreeze the encoder and optimize it with AdamW or
   SGD at `encoder_lr`.
8. For each image, encode its crops, pool with the configured head, compute
   the loss, and scale that loss by `1 / bags_in_outer_batch` before backward.
9. Clip gradients across encoder and head.
10. Evaluate the monitoring loader after each epoch.
11. Restore the encoder and head state with the best monitoring loss.
12. Predict the held-out outer evaluation fold once.

The `1 / bags_in_outer_batch` scaling lets the nominal batch size control the
effective gradient while each variable-length bag is encoded separately.
This avoids concatenating every crop from all bags into one very large encoder
batch. `encoder_batch_size` separately chunks crops through the encoder.

The supplied configurations use:

- AdamW for the encoder
- Adam for the head
- encoder learning rate `1e-5`
- head learning rate `1e-4`
- encoder weight decay `1e-4`
- encoder frozen for the first epoch
- FP32 by default
- gradient clipping at norm 1.0
- gradient checkpointing enabled
- 100 maximum epochs

The saved hyperparameter variant named `lr5e6_freeze2` instead used encoder
learning rate `5e-6` and a two-epoch warm freeze.

## Early stopping and the inner validation split

`validation.inner_val_fraction` determines what model-selection data is used.

### Nonzero inner-validation fraction

The outer training fold is split into fit and inner-validation images. Only fit
images are optimized against. The inner-validation images choose the best
epoch. The outer evaluation fold is used only once, after the best state is
restored.

This is the cleaner option for an exploratory frozen-versus-fine-tuned
comparison. The supplied recommendation is `0.15` or `0.2`.

### Zero inner-validation fraction

The outer evaluation fold is also the monitoring set. Best-epoch selection is
therefore performed on the same images later reported as
out-of-fold performance. The repository documentation explicitly identifies
this as matching the paper protocol but giving optimistic estimates.

All supplied clinical configurations and the saved 603 run use `0.0`.

Monitoring is based on loss, not AUC or macro F1. Early stopping therefore
selects the epoch with the lowest validation loss even when a later epoch might
have a better ranking metric.

## Shared targets, probabilities, and metrics

### Loss

- Binary task: one output logit and `BCEWithLogitsLoss`.
- Multiclass task: one logit per class and `CrossEntropyLoss`.

### Conversion to clinical predictions

Text labels are converted to integer indices in alphabetical class-name order.
For a binary task:

```text
P(class index 1) = sigmoid(logit_0)
prediction = 1 if P(class index 1) >= 0.5 else 0
```

For a multiclass task:

```text
P(class i) = softmax(logits)[i]
prediction = argmax(P)
```

This has an important semantic consequence for binary endpoints: index 1 is
the second class in alphabetical order, not necessarily the clinically named
"positive" class. Before interpreting a positive logit or probability, check
`class_names` or the mapping used to construct the task.

### Metrics

The code reports:

- accuracy
- macro F1
- ROC AUC
- average precision

Binary AUC and average precision use the positive-class probability.
Multiclass AUC uses macro one-vs-rest ROC AUC; multiclass average precision is
macro averaged over one-hot class targets.

### Out-of-fold predictions

Each outer fold contributes predictions only for its held-out images. The
engine writes those logits into a task-length OOF table and marks which images
were observed. In normal stratified cross-validation, every image appears in
one evaluation fold exactly once.

`oof_predictions.csv` contains:

- `sample_id`
- integer `label`
- `logit_0`, `logit_1`, ... as saved
- integer `prediction`
- `observed`

The file contains logits, not a separate probability column. Apply sigmoid or
softmax as above if probabilities are needed.

## Frozen-versus-fine-tuned comparison

`--mode both` runs the two arms sequentially. It then merges their fold-level
metric tables by:

```text
dataset, feature, fold
```

For each metric it computes:

```text
delta = fine_tuned_metric - frozen_metric
```

The comparison files contain:

- `paired_fold_comparison.csv`: one row per dataset/feature/fold with both
  modes and deltas.
- `paired_fold_summary.csv`: per-task mean, standard deviation, win count,
  95% bootstrap interval, and paired sign-flip p-value.

The sign-flip test treats fold deltas as exchangeable. The documentation
correctly cautions that folds share training data and are not independent, so
the p-value is descriptive rather than a clean external-population test.

## Persistence, logging, and caching

Each mode writes a redacted `resolved_config.json` and a `run.log`. Comet is
optional; when enabled, it logs fold metrics, epoch histories, OOF outputs,
and the fold table.

The live-frozen embedding cache uses atomic writes so an interrupted save does
not leave a partial final file. It warns at 70 GB and stops writing new entries
at 150 GB by default, but computation can continue.

`experiment.embedding_cache_size` bounds the per-dataset in-memory LRU of
frozen bags. A value of zero disables that in-memory bag cache. The persistent
NPZ cache is configured separately through the `embedding_cache` section.

## What gets saved for clinical prediction

The current code reports predictions and metrics but does **not** save the
trained clinical head, nor does it save the best fine-tuned encoder plus head
as a deployable model. Best states live only in memory during each fold and are
discarded after evaluation.

It also has no separate command or dataset for scoring a new, previously
unseen patient image. To make a production-style predictor, the following
would need to be added:

1. Save a complete model artifact containing encoder configuration, head
   configuration, class order, fitted normalization mean/std, preprocessing
   configuration, and weights.
2. Either retrain on all development data after model selection or define how
   one fold's model is selected for deployment.
3. Add a single-image inference entry point that performs the same marker
   mapping, preprocessing, crop extraction, padding, normalization, and
   pooling.
4. Persist probabilities and calibration information, not only evaluation
   logits.
5. Validate on an external patient-level and preferably site-level holdout set.

Without those pieces, the present package should be understood as a benchmark
and evidence-generation system, not a clinical diagnostic product.

## The saved `603_Conv_lr5e6_freeze2` run

The saved run is under:

```text
clinical_benchmark/results/603_Conv_lr5e6_freeze2/
```

Its resolved configuration shows:

- checkpoint: `ImmuVis-603-beta-768-ma1.pth`
- datasets: `danenberg`, `cords`
- 10-fold cross-validation
- seed 42
- gated ABMIL with 8 heads and hidden width 256
- head learning rate `1e-4`
- encoder learning rate `5e-6`
- encoder frozen for two epochs
- `frozen_source: live`
- `inner_val_fraction: 0.0`

This means the saved frozen arm is **live frozen**, not the precomputed-paper
source. It uses ImmuVis to recompute embeddings from source images. It should
not be described as an exact paper-embedding reproduction.

The `frozen/` folder contains 70 completed folds across seven tasks:

| Dataset | Feature | Images | Accuracy | Macro F1 | AUC | Average precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cords | DX.name | 1881 | 0.854 | 0.845 | 0.924 | 0.888 |
| cords | Grade | 1951 | 0.636 | 0.533 | 0.787 | 0.576 |
| cords | Relapse | 1907 | 0.600 | 0.593 | 0.640 | 0.601 |
| danenberg | ERBB2_pos | 679 | 0.948 | 0.867 | 0.930 | 0.771 |
| danenberg | ERStatus | 763 | 0.856 | 0.766 | 0.891 | 0.966 |
| danenberg | Grade | 765 | 0.664 | 0.499 | 0.763 | 0.538 |
| danenberg | PAM50 | 679 | 0.517 | 0.454 | 0.754 | 0.465 |

These are OOF summary values with early stopping performed on the same outer
evaluation folds because `inner_val_fraction` is zero. They are useful as
benchmark evidence, but they are not yet a controlled test of fine-tuning.

The `finetune/` folder currently contains only `resolved_config.json`; it has
no fold metrics, histories, or OOF predictions. Therefore this particular
saved directory does not yet contain a completed fine-tuned arm or a completed
paired comparison.

## How to run it

From the repository root:

```bash
python -m clinical_benchmark \
  --config configs/clinical_benchmark_603_Conv.yaml \
  --mode frozen
```

Fine-tuned arm:

```bash
python -m clinical_benchmark \
  --config configs/clinical_benchmark_603_Conv.yaml \
  --mode finetune
```

Matched comparison from source images:

```bash
python -m clinical_benchmark \
  --config configs/clinical_benchmark_603_Conv.yaml \
  --mode both \
  --frozen-source live \
  --inner-val-fraction 0.15 \
  --output-dir clinical_benchmark/results/603_Conv_matched
```

Inspect task counts without training:

```bash
python -m clinical_benchmark \
  --config configs/clinical_benchmark_603_Conv.yaml \
  --dry-run
```

## Important limitations and fairness checks

1. **No external holdout:** train and test metadata are pooled for outer
   patient-grouped CV.
3. **Optimistic defaults:** `inner_val_fraction: 0` uses the outer evaluation
   fold for early stopping.
4. **Class filtering uses pooled data:** rare-class filtering occurs before CV
   at task construction time.
5. **No calibration:** probabilities are model scores; there is no calibration
   split, reliability analysis, or clinical threshold selection.
6. **Threshold is fixed:** binary predictions use 0.5 regardless of costs or
   prevalence.
7. **No model artifact:** trained fold models are not persisted.
8. **No inference API/CLI:** there is no command that accepts one new image and
   returns a prediction.
9. **Preprocessing must match:** frozen precomputed embeddings and pixel-mode
   re-encoding can differ if the old extraction pipeline is not reproduced
   exactly.
10. **Linear and LogReg are different probes:** `linear` is an Adam-trained
    PyTorch mean-pooled head. `logistic_regression` uses scikit-learn with
    explicit L2 regularization.
11. **Binary class order is alphabetical:** verify which index represents the
    clinically meaningful positive class.
12. **Paired fold tests are descriptive:** shared training images violate a
    simple independence assumption.

The cleanest scientific use of the package is:

1. Validate precomputed frozen behavior against the paper's frozen embeddings.
2. Run live-frozen and fine-tuned modes from the same checkpoint, crops,
   preprocessing, classes, and fold seed.
3. Use an inner validation split for early stopping.
4. Fit preprocessing/normalization statistics only on training data.
5. Report OOF metrics and paired fold differences.
6. Add patient-level and external-site validation before making clinical claims.

