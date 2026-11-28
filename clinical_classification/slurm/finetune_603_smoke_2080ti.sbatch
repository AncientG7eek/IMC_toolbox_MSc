#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --account=mim
#SBATCH --qos=kacpie_common
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/immuvis/slurm-logs/finetune_603_smoke_%j.err
#SBATCH --output=/home/kacpie/immuvis/slurm-logs/finetune_603_smoke_%j.out
#SBATCH --job-name=ft603_smoke

set -euo pipefail

source /home/kacpie/immuvis/code/.venv/bin/activate
cd /home/kacpie/immuvis/code

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BATCH_SIZE="${SMOKE_BATCH_SIZE:-16}"
ENCODER_BATCH_SIZE="${SMOKE_ENCODER_BATCH_SIZE:-${BATCH_SIZE}}"
MARKER_BATCH_SIZE="${SMOKE_MARKER_BATCH_SIZE:-4}"
MAX_PATCHES="${SMOKE_MAX_PATCHES:-64}"
OUTPUT_DIR="${SMOKE_OUTPUT_DIR:?SMOKE_OUTPUT_DIR is required}"

echo "Smoke batch sizes: bags=${BATCH_SIZE} crops=${ENCODER_BATCH_SIZE}"
nvidia-smi

python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_patch_finetune.yaml \
  --mode finetune \
  --head gated_abmil \
  --dataset danenberg \
  --feature Grade \
  --num-folds 2 \
  --epochs 3 \
  --patience 3 \
  --batch-size "${BATCH_SIZE}" \
  --encoder-batch-size "${ENCODER_BATCH_SIZE}" \
  --marker-batch-size "${MARKER_BATCH_SIZE}" \
  --max-crops-per-image "${MAX_PATCHES}" \
  --precision fp32 \
  --gradient-checkpointing \
  --inner-val-fraction 0.15 \
  --no-comet \
  --output-dir "${OUTPUT_DIR}"
