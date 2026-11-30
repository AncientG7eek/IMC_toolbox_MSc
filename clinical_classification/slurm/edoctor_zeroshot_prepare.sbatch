#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=10:00:00
#SBATCH --partition=common
#SBATCH --error=slurm-logs/edoctor_zeroshot_prepare_%j.err
#SBATCH --output=slurm-logs/edoctor_zeroshot_prepare_%j.out
#SBATCH --job-name=edoctor_zeroshot_prepare

set -euo pipefail
source "${ENV_ROOT:-.venv}/bin/activate"
cd "${PROJECT_ROOT:-$(pwd)}"
export PYTHONUNBUFFERED=1

MODEL="ImmuVis-603-beta-768-ma1"
BASE_CONFIG="configs/thesis/clinical_benchmark_603_Conv.yaml"
EXTERNAL_METADATA="${EXTERNAL_METADATA:-${IMMUVIS_METADATA_ROOT:?set IMMUVIS_METADATA_ROOT}/ImmuVis-603_jackson}"
EXTERNAL_SUITE="${SUITE_ROOT:-${IMMUVIS_OUTPUT_ROOT:-results}/edoctor_crossdomain}"
EXTERNAL_EMBEDDINGS="${EXTERNAL_EMBEDDINGS:-${IMMUVIS_DATA_ROOT:?set IMMUVIS_DATA_ROOT}/embeddings/ImmuVis-603_jackson}"

python scripts/extract_clinical_embeddings.py \
  --config "$BASE_CONFIG" \
  --dataset jackson-basel \
  --model-name "$MODEL" \
  --output-dir "$EXTERNAL_EMBEDDINGS" \
  --crop-size 128 \
  --embedding-batch-size 32 \
  --file-extension tiff \
  --device cpu \
  --overwrite

python scripts/build_clinical_patch_tables.py \
  --embeddings-dir "$EXTERNAL_EMBEDDINGS" \
  --clinical-table "${IMMUVIS_CLINICAL_TABLE:?set IMMUVIS_CLINICAL_TABLE}" \
  --patient-config configs/clinical_patient_features.yaml \
  --model "$MODEL" \
  --dataset jackson-basel \
  --feature grade \
  --feature clinical_type \
  --feature diseasestatus \
  --join-key panel-image \
  --output-dir "$EXTERNAL_METADATA" \
  --force

python -m edoctor.build_zeroshot \
  --config "$BASE_CONFIG" \
  --output-dir "$EXTERNAL_SUITE"
