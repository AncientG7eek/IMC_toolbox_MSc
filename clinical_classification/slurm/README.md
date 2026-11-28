# Slurm templates

The scripts retain the thesis experiment names and checkpoint paths. They are
templates, not portable defaults. Before submitting:

- install the external foundation-model package;
- set the checkpoint, metadata and output paths in `configs/thesis/`;
- set `COMET_API_KEY` or `~/.comet.config` if Comet logging is enabled;
- verify the partition, QoS, GPU and wall-time limits of the target cluster.

The generic benchmark can be tested without Slurm using the dummy adapter in
`configs/examples/clinical_benchmark_dummy.yaml`.
