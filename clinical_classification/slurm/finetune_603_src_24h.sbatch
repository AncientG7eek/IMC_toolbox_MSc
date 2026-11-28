#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx5000:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/finetune_603_src_%j.err
#SBATCH --output=/home/kacpie/sbatch/finetune_603_src_%j.out
#SBATCH --job-name=ft603_src

set -euo pipefail

source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATASET="${DATASET:?DATASET must be supplied}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR must be supplied}"
FEATURE_ARGS=()
if [[ -n "${FEATURE:-}" ]]; then
  FEATURE_ARGS=(--feature "${FEATURE}")
fi

if [[ -z "${COMET_API_KEY:-}" && ! -f "${HOME}/.comet.config" ]]; then
  echo "Configure Comet through COMET_API_KEY or ~/.comet.config." >&2
  exit 2
fi

echo "Dataset: ${DATASET}"
echo "Output: ${OUTPUT_DIR}"
echo "Started: $(date -Is)"
nvidia-smi

python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_src_finetune.yaml \
  --mode finetune \
  --head gated_abmil \
  --dataset "${DATASET}" \
  "${FEATURE_ARGS[@]}" \
  --num-folds 5 \
  --epochs 30 \
  --patience 10 \
  --max-crops-per-image 9 \
  --batch-size 16 \
  --encoder-batch-size 16 \
  --num-workers 8 \
  --precision bf16 \
  --no-gradient-checkpointing \
  --inner-val-fraction 0.15 \
  --comet \
  --output-dir "${OUTPUT_DIR}"

echo "Completed: $(date -Is)"
