#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=10:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/edoctor_serial_%j.err
#SBATCH --output=/home/kacpie/sbatch/edoctor_serial_%j.out
#SBATCH --job-name=edoctor_serial

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification
export PYTHONUNBUFFERED=1

BASE_CONFIG="${BASE_CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
SUITE_ROOT="${SUITE_ROOT:-results/edoctor_suite}"
MANIFEST="${SUITE_ROOT}/suite_manifest.csv"
START_INDEX="${START_INDEX:-0}"
END_INDEX="${END_INDEX:-17}"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Suite manifest not found: $MANIFEST" >&2
  exit 2
fi

for ((index=START_INDEX; index<=END_INDEX; index++)); do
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
' "$MANIFEST" "$index"
      ); then
    echo "Failed to parse manifest row ${index}" >&2
    exit 3
  fi

  if [[ -z "${REGISTRY_DATASET:-}" ]]; then
    echo "Manifest row ${index} is incomplete" >&2
    exit 4
  fi

  IFS='|' read -r -a DATASET_NAMES <<< "$DATASETS"
  DATASET_ARGS=()
  for dataset in "${DATASET_NAMES[@]}"; do
    DATASET_ARGS+=(--dataset "$dataset")
  done

  echo "=== EDoctor experiment ${index}: ${EXPERIMENT} ==="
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
done
