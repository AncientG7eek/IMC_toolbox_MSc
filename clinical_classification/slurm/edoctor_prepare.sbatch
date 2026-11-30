#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=common
#SBATCH --error=slurm-logs/edoctor_prepare_%j.err
#SBATCH --output=slurm-logs/edoctor_prepare_%j.out
#SBATCH --job-name=edoctor_prepare

set -euo pipefail
source "${ENV_ROOT:-.venv}/bin/activate"
cd "${PROJECT_ROOT:-$(pwd)}"
export PYTHONUNBUFFERED=1

BASE_CONFIG="${BASE_CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
SUITE_ROOT="${SUITE_ROOT:-${IMMUVIS_OUTPUT_ROOT:-results}/edoctor_suite}"

python -m edoctor.build_suite \
  --config "$BASE_CONFIG" \
  --output-dir "$SUITE_ROOT"
