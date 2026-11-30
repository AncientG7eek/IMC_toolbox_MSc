# Thesis configurations

These YAML files are reproduction templates. They use environment variables
instead of private server paths:

| Variable | Meaning |
| --- | --- |
| `IMMUVIS_ROOT` | External ImmuVis checkout |
| `IMMUVIS_MODEL_ROOT` | Checkpoint and architecture YAML directory |
| `IMMUVIS_DATA_ROOT` | Data, embeddings and patch-cache root |
| `IMMUVIS_METADATA_ROOT` | Precomputed metadata tables |
| `IMMUVIS_PATCH_CACHE` | Quantized 128x128 patch cache |
| `IMMUVIS_OUTPUT_ROOT` | Experiment output directory |
| `IMMUVIS_CLINICAL_TABLE` | Long-format clinical table for EDoctor preparation |

`IMMUVIS_ROOT/configs/all_panels_config.yaml` and
`IMMUVIS_ROOT/configs/all_markers_tokenizer.yaml` are external inputs and are
not copied into this repository.

Set the roots before running:

```bash
cp configs/thesis/env.example configs/thesis/env.local
${EDITOR:-nano} configs/thesis/env.local
set -a
source configs/thesis/env.local
set +a
```

Do not commit `env.local`. The YAML files can then be run without editing paths:

```bash
python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_src_finetune.yaml \
  --mode finetune \
  --no-comet
```

The fine-tuning configs operate on the preprocessed quantized patch cache. They
disable image preprocessing and Butterworth denoising and retain percentile
scaling only. The raw-image base configuration uses arcsinh, Butterworth and
percentile scaling.
