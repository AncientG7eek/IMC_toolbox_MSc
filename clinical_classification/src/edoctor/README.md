# EDoctor

`EDoctor` is a hierarchical, parent-conditioned classifier for foundation-model MIL bags.
It predicts multiple clinical features in dependency order and masks classes
that are invalid under already predicted parent values.

## Experiment configuration

Add an `edoctor` section to an existing clinical benchmark YAML:

```yaml
edoctor:
  # Example path for a YAML file in configs/thesis.
  # Paths are resolved relative to the benchmark YAML file.
  schema: ../../src/edoctor/configs/example_schema.yaml
  # Replace with the patient/image profile table for the run.
  profile_table: /path/to/clinical_profiles.csv
  primary_feature: disease_type
  attention_hidden_dim: 128
  attention_heads: 4
  context_dim: 64
  hidden_dim: 256
  dropout: 0.0
```

The profile table must contain one row per image:

```csv
sample_id,dataset,split,img_path,patient_id,tissue_type,disease_type,grade
img001,danenberg,train,image_001.tiff,patient001,breast,invasive_breast_carcinoma,grade_2
```

`patient_id` is optional, but when present EDoctor uses patient-grouped
stratified folds. Crop coordinates are obtained from the existing
`train_meta` and `test_meta` files.

If `profile_table` is omitted, EDoctor builds labels from the long metadata
using `label_sources`:

```yaml
edoctor:
  schema: ../edoctor/configs/example_schema.yaml
  primary_feature: disease_type
  label_sources:
    disease_type: DX.name
    grade: Grade
```

Run a dry check:

```bash
python -m edoctor \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --dry-run
```

The dependency-free smoke configuration uses the built-in dummy adapter and
the checked-in synthetic profile fixture:

```bash
python -m edoctor \
  --config configs/examples/edoctor_dummy.yaml \
  --dry-run
```

Run frozen 603 EDoctor:

```bash
python -m edoctor \
  --config configs/thesis/clinical_benchmark_603_Conv.yaml \
  --mode frozen
```

Outputs are written to `output_dir/<experiment_name>/`:

```text
frozen/
  fold_metrics.csv
  feature_metrics.csv
  folds.csv
  oof_predictions.csv
run.log
```

## Full experiment suite

The ready-to-submit suite is in `slurm/` and contains:

- Flat binary Grade baseline.
- Cross-cohort, Danenberg, and CORDS shared binary Grade heads.
- Cross-cohort, Danenberg, and CORDS conditional binary Grade heads.
- Cross-cohort and Danenberg three-class Grade variants.
- CPU-only frozen 603 Conv runs for every experiment. No encoder fine-tuning or
  GPU allocation is used.

Submit the complete workflow:

```bash
cd clinical_classification
bash slurm/submit_edoctor_suite.sh
```

The controller submits:

1. A preparation job that builds profile tables and schemas.
2. Two sequential CPU jobs: experiments 0–8 and 9–17.
3. An aggregation job dependent on both experiment jobs.

The two-job layout stays within cluster QOS limits that would reject an
eleven-task array. Each job writes results after every experiment, so completed
experiments remain available if a later experiment in the same range fails.

The suite consumes the precomputed `ImmuVis-603-beta-768-ma1` metadata and
crop-embedding arrays directly. It does not load source images or run the
encoder. Patient rows from the train and test metadata files are merged into
one patient-level bag before cross-validation.

The aggregation job merges EDoctor fold metrics into the existing:

```text
clinical_benchmark/results/experiment_registry.csv
clinical_benchmark/results/experiment_aggregate_summary.csv
clinical_benchmark/results/backbone_aggregate_summary.csv
clinical_benchmark/results/backbone_head_aggregate_summary.csv
```

EDoctor experiments are named `603_Conv_edoctor_*`, so they appear alongside
the existing 603 Conv, 610 ViT, and 614 Swin rows.

## Jackson-Basel zero-shot experiment

The cross-domain suite treats Jackson-Basel as an untouched external cohort.
It trains separately on Danenberg + CORDS and on Danenberg only, so breast
Grade transfer can be paired against a breast-only model. PAM50 is not
available in Jackson, so the disease node uses a compatible coarse receptor
subtype:

```text
HR+HER2-, HR+HER2+, HR-HER2+, HR-HER2-
```

The lung branch retains adenocarcinoma and squamous cell carcinoma. For both
binary and three-class Grade, the external matrix contains:

- gated ABMIL with a Grade-only output;
- multi-task gated ABMIL with independent disease and Grade heads;
- EDoctor flat, shared, and conditional heads;
- EDoctor shared Grade with the clinically known breast tissue.

The pooled models use the same per-dataset fold assignments as the tissue-only
models. The known-tissue variants use true tissue as context and exclude tissue
prediction from the training loss.

Submit preparation, training, and aggregation:

```bash
cd clinical_classification
bash slurm/submit_edoctor_zeroshot.sh
```

The preparation job builds separate Jackson metadata using the ready 603 batch
embeddings. Because the ready 603 batches contain only Danenberg and CORDS,
preparation first extracts frozen 603 embeddings for Jackson images on CPU
under `clinical_benchmark/embeddings/ImmuVis-603_jackson/`. It does not modify
the Danenberg/CORDS metadata or EDoctor suite.

Outputs are written under `clinical_benchmark/results/edoctor_crossdomain/`:

```text
external_model_summary.csv
external_comparison.csv
external_transfer_comparison.csv
external_macro_f1.png
results/<experiment>/external_fold_metrics.csv
results/<experiment>/external_predictions.csv
```

After both suites finish, `edoctor.analyze_full_matrix` writes
`results/edoctor_full_matrix_analysis/` by default:

- `transfer_effects.csv`: pooled-minus-tissue-only effects, with fold-level
  exact sign-flip tests, patient-level paired randomization tests, patient
  cluster-bootstrap intervals, and Holm correction.
- `model_summary.csv`: fold-level and patient-level Macro-F1 by model and
  evaluation domain.
- `macro_f1_transfer_forest.png`: effect sizes and 95% intervals.
- `macro_f1_heatmap.png`: model performance across breast, lung, and Jackson
  domains.

The completed disease-level and exact-path analysis is generated with:

```bash
python -m edoctor.analyze_paths \
  --internal-suite results/edoctor_suite \
  --control-suite results/edoctor_grade_control_aligned \
  --external-suite results/edoctor_crossdomain \
  --output-dir results/edoctor_full_matrix_analysis
```

This writes:

- `path_metrics.csv`: patient-level disease Macro-F1, tissue accuracy and exact
  tissue-disease-Grade path accuracy, with bootstrap confidence intervals.
- `disease_and_path_metrics.png`: disease and complete-path comparisons across
  breast, lung and Jackson domains.

The known-tissue, matched-ABMIL, Jackson transfer and path-analysis experiments
are complete. The repository distributes code and small regression fixtures,
not the large prediction archives or images.

## Components

- `EdoctorSchema`: dependency graph, class vocabularies, and valid-class masks.
- `AttentionPooler`: gated multi-head MIL pooling over crop embeddings.
- `EdoctorHead`: feature-specific classifiers conditioned on predicted parents.
- `EdoctorMILHead`: attention pooler plus EDoctor classifier.
- `edoctor_loss`: masked multi-task hierarchical cross-entropy.
- `greedy_decode` and `beam_decode`: valid-path inference.

During training, child heads are conditioned on **ground-truth parent labels**,
which avoids compounding early mistakes. During inference, they are conditioned
on previously predicted parents.

## Basic use

```python
import torch
from edoctor import EdoctorMILHead, EdoctorSchema, edoctor_loss

schema = EdoctorSchema.load("edoctor/configs/example_schema.yaml")
head = EdoctorMILHead(schema, embedding_dim=768)

# embeddings: B x crops x 768
# mask:       B x crops, True for padding
targets = {
    "tissue_type": torch.tensor([1, 2]),
    "disease_type": torch.tensor([2, 3]),
    "grade": torch.tensor([2, 1]),
}
outputs = head(
    embeddings,
    mask=mask,
    targets=targets,
    teacher_forcing=True,
)
loss, details = edoctor_loss(outputs, targets, schema)
loss.backward()
```

For a single bag:

```python
from edoctor import beam_decode

routes = beam_decode(head.classifier, outputs["bag_vectors"][0], beam_width=3)
print(routes[0].labels, routes[0].log_probability)
```

## Schema behavior

Root features have no parents. Child features define:

- `parents`: features whose predicted values condition this prediction.
- `classes`: classifier output vocabulary.
- `allowed_classes`: map from parent combination to valid child classes.
- `conditional_head`: create separate output projections for each allowed
  parent combination.
- `loss_weight`: relative contribution to the multi-task loss.

For multiple parents, values in an `allowed_classes` key are separated by `|`
in parent order.

## Important limitations

- Invalid or missing parent labels are ignored for child loss.
- Beam search increases the chance of retaining the correct parent path.
- The current implementation does not add an explicit margin between diseases
  or grades. Conditional and complete-path metrics expose valid-path errors
  that marginal feature scores can hide.
