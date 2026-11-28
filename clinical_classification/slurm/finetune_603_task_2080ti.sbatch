#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx_2080_ti:1
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --account=mim
#SBATCH --qos=kacpie_common
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/immuvis/slurm-logs/finetune_603_task_%j.err
#SBATCH --output=/home/kacpie/immuvis/slurm-logs/finetune_603_task_%j.out
#SBATCH --job-name=ft603_task

set -euo pipefail

source /home/kacpie/immuvis/code/.venv/bin/activate
cd /home/kacpie/immuvis/code

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TASK_ID="${TASK_ID:?TASK_ID must be supplied by the submitter}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ENCODER_BATCH_SIZE="${ENCODER_BATCH_SIZE:-${BATCH_SIZE}}"
MARKER_BATCH_SIZE="${MARKER_BATCH_SIZE:-4}"
MAX_PATCHES="${MAX_PATCHES:-64}"
if [[ -z "${COMET_API_KEY:-}" && ! -f "${HOME}/.comet.config" ]]; then
  echo "Configure Comet through COMET_API_KEY or ~/.comet.config." >&2
  exit 2
fi

case "${TASK_ID}" in
  0) DATASET="danenberg"; FEATURE="Grade" ;;
  1) DATASET="danenberg"; FEATURE="ERStatus" ;;
  2) DATASET="danenberg"; FEATURE="ERBB2_pos" ;;
  3) DATASET="danenberg"; FEATURE="PAM50" ;;
  4) DATASET="cords"; FEATURE="Grade" ;;
  5) DATASET="cords"; FEATURE="Relapse" ;;
  6) DATASET="cords"; FEATURE="DX.name" ;;
  *) echo "Unknown TASK_ID: ${TASK_ID}" >&2; exit 2 ;;
esac

OUTPUT_DIR="/home/kacpie/immuvis/results/603_Conv_finetune_parts/${DATASET}__${FEATURE}"

echo "Job: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Task: ${TASK_ID} ${DATASET}/${FEATURE}"
echo "Started: $(date -Is)"
echo "Comet project: immuvis-clinical"
echo "Comet workspace: ${COMET_WORKSPACE:-account-default}"

nvidia-smi

python -m clinical_benchmark \
  --config configs/thesis/clinical_benchmark_603_Conv_patch_finetune.yaml \
  --mode finetune \
  --head gated_abmil \
  --dataset "${DATASET}" \
  --feature "${FEATURE}" \
  --num-folds 10 \
  --epochs 100 \
  --patience 100 \
  --batch-size "${BATCH_SIZE}" \
  --encoder-batch-size "${ENCODER_BATCH_SIZE}" \
  --marker-batch-size "${MARKER_BATCH_SIZE}" \
  --max-crops-per-image "${MAX_PATCHES}" \
  --precision fp32 \
  --gradient-checkpointing \
  --inner-val-fraction 0.15 \
  --comet \
  --output-dir "${OUTPUT_DIR}"

echo "Completed: $(date -Is)"
