# Clinical benchmark plots

Generate the backbone/head macro-F1 comparison after updating either
aggregate summary:

```bash
cd clinical_classification

python -m clinical_benchmark.analysis.plot_backbone_head_macro_f1
```

Defaults:

- Classical results:
  `clinical_benchmark/classical/results/full/603_Conv/backbone_head_aggregate_summary.csv`
- Neural results:
  `clinical_benchmark/results/backbone_head_aggregate_summary.csv`
- Plot:
  `clinical_benchmark/analysis/figures/backbone_head_macro_f1.png`
- Sorted values used by the plot:
  `clinical_benchmark/analysis/figures/backbone_head_macro_f1_data.csv`

The bars show `avg_mean_macro_f1`. The red line shows
`avg_macro_f1_std`, averaged over folds by the aggregate summary. Bars are
sorted from highest to lowest mean macro-F1 from left to right.

Only neural results are background-colored:

- Light blue: `mode` starts with `frozen`
- Light orange: `mode` starts with `finetune`

Override the paths or output:

```bash
python -m clinical_benchmark.analysis.plot_backbone_head_macro_f1 \
  --classical-input /path/to/classical/backbone_head_aggregate_summary.csv \
  --neural-input /path/to/neural/backbone_head_aggregate_summary.csv \
  --output clinical_benchmark/analysis/figures/my_comparison.png
```

## Input-representation triplets

After the ImmuVisConv classical job finishes (stored under the internal
`603_Conv` result path), generate the four-panel comparison of handcrafted IMC
features, mean frozen Foundation embeddings and their joined representation:

```bash
cd clinical_classification

python -m clinical_benchmark.analysis.plot_input_triplets
python -m clinical_benchmark.analysis.input_representation_statistics
```

Defaults:

- Input:
  `clinical_benchmark/classical/results/full/603_Conv_input_triplets/fold_metrics.csv`
- Model: `logistic_l2`
- Inputs:
  - `handcrafted_crop/source`
  - `frozen_embeddings/mean`
  - `frozen_embeddings_handcrafted/mean`
- Plot:
  `clinical_benchmark/analysis/figures/input_triplets_logistic_l2.png`
- Plot values:
  `clinical_benchmark/analysis/figures/input_triplets_logistic_l2_data.csv`
- Paired statistics:
  `clinical_benchmark/analysis/tables/input_triplets_logistic_l2_statistics.csv`

The plot shows fold means with fold standard-deviation error bars for accuracy,
macro-F1, ROC AUC and average precision. Internal field names are rendered with
publication labels, for example `DX.name` becomes `Diagnosis`, `ERStatus`
becomes `ER status` and the embedding arm is named `Foundation embeddings`.
The statistics table uses a two-sided paired Wilcoxon signed-rank test on
identical outer folds. Macro-F1 is the primary outcome and the other metrics
are secondary. Holm correction is reported both within each task/metric family
of three pairwise comparisons and across all macro-F1 comparisons.
