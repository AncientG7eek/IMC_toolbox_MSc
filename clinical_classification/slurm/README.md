# Slurm templates

The active scripts retain the thesis experiment names. They are templates, not
portable defaults. Before submitting:

- install the external foundation-model package;
- set the roots in `configs/thesis/env.local`;
- set `PROJECT_ROOT` and `ENV_ROOT` if they differ from the submission
  directory and `.venv`;
- create `slurm-logs/` before submission for the relative `--output`/`--error`
  paths;
- set `IMMUVIS_CLINICAL_TABLE` for the EDoctor preparation script;
- set `COMET_API_KEY` or `~/.comet.config` if Comet logging is enabled;
- verify the partition, GPU and wall-time limits of the target cluster; choose
  a QoS with `sbatch --qos=<name>` if the default QoS is not acceptable.

EDoctor scripts use `IMMUVIS_OUTPUT_ROOT` for suite and analysis outputs when
it is set, otherwise they write below `results/`.

Server-specific scripts from the earlier ImmuVis setup are in `legacy/` and are
kept for provenance only. Use `finetune_template.sbatch` for a portable
fine-tuning template.

The generic benchmark can be tested without Slurm using the dummy adapter in
`configs/examples/clinical_benchmark_dummy.yaml`.
