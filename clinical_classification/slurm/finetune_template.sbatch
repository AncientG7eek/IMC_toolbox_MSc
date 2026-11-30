#!/bin/bash
#SBATCH --job-name=imc-finetune
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
ENV_ROOT="${ENV_ROOT:-${PROJECT_ROOT}/.venv}"
CONFIG="${CONFIG:?Set CONFIG to a thesis configuration.}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR for experiment results.}"

source "${ENV_ROOT}/bin/activate"
cd "${PROJECT_ROOT}"

python -m clinical_benchmark \
  --config "${CONFIG}" \
  --mode finetune \
  --no-comet \
  --output-dir "${OUTPUT_DIR}"
