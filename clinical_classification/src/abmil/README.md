# ABMIL experiment code

`src/run_abmil.py` trains gated ABMIL on a precomputed crop-embedding
repository. It is independent of the foundation-model architecture: supply
train/test metadata tables and `.npy` embedding batches.

```bash
python src/abmil/src/run_abmil.py \
  --model foundation_model \
  --train-meta data/foundation_model/train_meta_table.csv \
  --test-meta data/foundation_model/test_meta_table.csv \
  --output-dir results/abmil
```

The module treats embedding arrays as `(crops, dimensions)` or reduces a
trailing spatial axis before ABMIL.
