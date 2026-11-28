# Foundation-model adapters

The clinical benchmark does not contain a foundation-model architecture.
Instead, a user-provided adapter supplies the model, its weights, its
preprocessing and its image/embedding loading.

The contract is defined in `base.py`. Implement
`FoundationModelAdapter` in an external package and point the benchmark
configuration at it:

```yaml
foundation_model:
  adapter: my_immuvis_adapter:ImmuVisAdapter
  checkpoint: /path/to/model.pth
  config: /path/to/model_config.yaml
  embedding_dim: 768
  options:
    image_roots:
      train: /path/to/train
      test: /path/to/test
```

The adapter must implement:

- `load_runtime`: read its configuration and image locations;
- `load_model`: load architecture and weights;
- `embedding_dim`: expose the crop-embedding width;
- `list_images`: map image stems to paths for a split;
- `load_image`: return a preprocessed `C x H x W` tensor and optional channel IDs;
- `encode`: return differentiable `B x D` crop embeddings.

`DummyFoundationAdapter` is a tiny implementation used by tests. It is not a
scientific model.
