#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --partition=common
#SBATCH --error=slurm-logs/edoctor_aggregate_%j.err
#SBATCH --output=slurm-logs/edoctor_aggregate_%j.out
#SBATCH --job-name=edoctor_aggregate

set -euo pipefail
source "${ENV_ROOT:-.venv}/bin/activate"
cd "${PROJECT_ROOT:-$(pwd)}"

SUITE_ROOT="${SUITE_ROOT:-${IMMUVIS_OUTPUT_ROOT:-results}/edoctor_suite}"
REGISTRY="${REGISTRY:-${SUITE_ROOT}/experiment_registry.csv}"
SUMMARIES_DIR="${SUMMARIES_DIR:-${SUITE_ROOT}}"

python -m clinical_benchmark.results.experiment_summary \
  --results-dir "${SUITE_ROOT}/results" \
  --registry "$REGISTRY" \
  --summaries-dir "$SUMMARIES_DIR"

python -m edoctor.compare \
  --suite-root "$SUITE_ROOT"

python -m edoctor.plot_internal \
  --suite-root "$SUITE_ROOT"
