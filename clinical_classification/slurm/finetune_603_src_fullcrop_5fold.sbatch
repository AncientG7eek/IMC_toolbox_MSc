#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx5000:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/finetune_603_src_fullcrop_5fold_%j.err
#SBATCH --output=/home/kacpie/sbatch/finetune_603_src_fullcrop_5fold_%j.out
#SBATCH --job-name=ft603_full_5fold

set -euo pipefail

source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR must be supplied}"
FEATURE="${FEATURE:-Grade}"
if [[ -e "${OUTPUT_DIR}" ]]; then
  echo "Refusing to overwrite existing fine-tuning output: ${OUTPUT_DIR}" >&2
  exit 2
fi

if [[ -z "${COMET_API_KEY:-}" && ! -f "${HOME}/.comet.config" ]]; then
  echo "Configure Comet through COMET_API_KEY or ~/.comet.config." >&2
  exit 2
fi

echo "Five-fold full-crop Danenberg ${FEATURE} fine-tuning: ${OUTPUT_DIR}"
echo "Started: $(date -Is)"

python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_src_fullcrop_finetune.yaml \
  --mode finetune \
  --head gated_abmil \
  --device cuda \
  --dataset danenberg \
  --feature "${FEATURE}" \
  --num-folds 5 \
  --epochs 30 \
  --patience 10 \
  --batch-size 16 \
  --encoder-batch-size 8 \
  --num-workers 8 \
  --precision bf16 \
  --gradient-checkpointing \
  --inner-val-fraction 0.15 \
  --comet \
  --output-dir "${OUTPUT_DIR}"

echo "Completed: $(date -Is)"
