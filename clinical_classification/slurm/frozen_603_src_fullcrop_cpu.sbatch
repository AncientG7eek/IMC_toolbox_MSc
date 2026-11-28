#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/frozen_603_src_fullcrop_%j.err
#SBATCH --output=/home/kacpie/sbatch/frozen_603_src_fullcrop_%j.out
#SBATCH --job-name=frozen603_full

set -euo pipefail

source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT must be supplied}"
LOGREG_OUTPUT="${OUTPUT_ROOT}/logreg"
ABMIL_OUTPUT="${OUTPUT_ROOT}/gated_abmil"

if [[ -e "${LOGREG_OUTPUT}" || -e "${ABMIL_OUTPUT}" ]]; then
  echo "Refusing to overwrite existing frozen-full output:" >&2
  [[ -e "${LOGREG_OUTPUT}" ]] && echo "  ${LOGREG_OUTPUT}" >&2
  [[ -e "${ABMIL_OUTPUT}" ]] && echo "  ${ABMIL_OUTPUT}" >&2
  exit 2
fi

if [[ -z "${COMET_API_KEY:-}" && ! -f "${HOME}/.comet.config" ]]; then
  echo "Configure Comet through COMET_API_KEY or ~/.comet.config." >&2
  exit 2
fi

echo "Frozen full-crop output root: ${OUTPUT_ROOT}"
echo "Started: $(date -Is)"

python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_src_fullcrop_finetune.yaml \
  --mode frozen \
  --frozen-source precomputed \
  --head logistic_regression \
  --device cpu \
  --num-folds 5 \
  --inner-val-fraction 0.15 \
  --comet \
  --output-dir "${LOGREG_OUTPUT}"

python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_src_fullcrop_finetune.yaml \
  --mode frozen \
  --frozen-source precomputed \
  --head gated_abmil \
  --device cpu \
  --num-folds 5 \
  --epochs 30 \
  --patience 10 \
  --batch-size 16 \
  --inner-val-fraction 0.15 \
  --comet \
  --output-dir "${ABMIL_OUTPUT}"

echo "Completed: $(date -Is)"
