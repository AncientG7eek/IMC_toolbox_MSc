#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/build_603_patch_cache_%j.err
#SBATCH --output=/home/kacpie/sbatch/build_603_patch_cache_%j.out
#SBATCH --job-name=603_patch_cache

set -euo pipefail

source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

CONFIG="${CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-/raid_encrypted/immucan/kacpie/transfer/603_patch_cache}"
OVERWRITE="${OVERWRITE:-0}"

echo "Job: ${SLURM_JOB_ID:-manual}"
echo "Host: $(hostname)"
echo "Config: ${CONFIG}"
echo "Output: ${OUTPUT_DIR}"
echo "Started: $(date -Is)"

for split in train test; do
  for dataset in danenberg cords; do
    image_dir="/raid_encrypted/immucan/immuvis_split_600/${split}/${dataset}/imgs"
    if [[ ! -d "${image_dir}" ]]; then
      echo "Missing image directory: ${image_dir}" >&2
      exit 2
    fi
    image_count="$(find -L "${image_dir}" -maxdepth 1 -type f -name '*.tiff' | wc -l)"
    echo "${split}/${dataset}: ${image_count} readable TIFFs"
    if [[ "${image_count}" -eq 0 ]]; then
      echo "No TIFF links found in ${image_dir}" >&2
      exit 2
    fi
  done
done

mkdir -p "$(dirname "${OUTPUT_DIR}")"
df -h "$(dirname "${OUTPUT_DIR}")"
df -i "$(dirname "${OUTPUT_DIR}")"

args=(
  scripts/build_quantized_patch_cache.py
  --config "${CONFIG}"
  --output-dir "${OUTPUT_DIR}"
)
if [[ "${OVERWRITE}" == "1" ]]; then
  args+=(--overwrite)
fi

python "${args[@]}"

echo "Completed: $(date -Is)"
du -sh "${OUTPUT_DIR}"
find "${OUTPUT_DIR}" -type f -name '*.tiff' | wc -l
wc -l "${OUTPUT_DIR}/patch_manifest.csv"
