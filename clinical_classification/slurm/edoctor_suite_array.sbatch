#!/bin/bash

#SBATCH --array=0-17%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=10:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/edoctor_%A_%a.err
#SBATCH --output=/home/kacpie/sbatch/edoctor_%A_%a.out
#SBATCH --job-name=edoctor

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification
export PYTHONUNBUFFERED=1

BASE_CONFIG="${BASE_CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
SUITE_ROOT="${SUITE_ROOT:-results/edoctor_suite}"
MANIFEST="${SUITE_ROOT}/suite_manifest.csv"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Suite manifest not found: $MANIFEST" >&2
  exit 2
fi

if ! IFS=$'\t' read -r \
    EXPERIMENT DATASETS PROFILE_TABLE SCHEMA PRIMARY_FEATURE \
    TARGET_FEATURE HEAD_LABEL REGISTRY_DATASET < <(
  python -c '
import pandas as pd
import sys
frame = pd.read_csv(sys.argv[1], dtype=str)
row = frame.iloc[int(sys.argv[2])]
columns = [
    "experiment", "datasets", "profile_table", "schema",
    "primary_feature", "target_feature", "head_label", "registry_dataset"
]
print("\t".join(row[column] for column in columns))
' "$MANIFEST" "${SLURM_ARRAY_TASK_ID}"
    ); then
  echo "Failed to parse manifest row ${SLURM_ARRAY_TASK_ID}" >&2
  exit 3
fi

IFS='|' read -r -a DATASET_NAMES <<< "$DATASETS"
DATASET_ARGS=()
for dataset in "${DATASET_NAMES[@]}"; do
  DATASET_ARGS+=(--dataset "$dataset")
done

echo "=== ${EXPERIMENT} ==="
python -m edoctor \
  --config "$BASE_CONFIG" \
  --mode frozen \
  --device cpu \
  "${DATASET_ARGS[@]}" \
  --schema "$SCHEMA" \
  --profile-table "$PROFILE_TABLE" \
  --output-dir "${SUITE_ROOT}/results" \
  --experiment-name "$EXPERIMENT" \
  --head-label "$HEAD_LABEL" \
  --target-feature "$TARGET_FEATURE" \
  --primary-feature "$PRIMARY_FEATURE" \
  --registry-dataset "$REGISTRY_DATASET"
