#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=10:00:00
#SBATCH --partition=common
#SBATCH --error=slurm-logs/edoctor_grade_control_%j.err
#SBATCH --output=slurm-logs/edoctor_grade_control_%j.out
#SBATCH --job-name=edoctor_grade_ctl

set -euo pipefail
source "${ENV_ROOT:-.venv}/bin/activate"
cd "${PROJECT_ROOT:-$(pwd)}"
export PYTHONUNBUFFERED=1

BASE_CONFIG="${BASE_CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
SOURCE_SUITE="${SOURCE_SUITE:-${IMMUVIS_OUTPUT_ROOT:-results}/edoctor_suite}"
SUITE_ROOT="${SUITE_ROOT:-${IMMUVIS_OUTPUT_ROOT:-results}/edoctor_grade_control_aligned}"
MANIFEST="${SUITE_ROOT}/suite_manifest.csv"

python -m edoctor.build_grade_control \
  --config "$BASE_CONFIG" \
  --source-suite "$SOURCE_SUITE" \
  --output-dir "$SUITE_ROOT"

rows=$(python -c 'import pandas as pd,sys; print(len(pd.read_csv(sys.argv[1])))' "$MANIFEST")
START_INDEX="${START_INDEX:-0}"
END_INDEX="${END_INDEX:-$((rows - 1))}"
for ((index=START_INDEX; index<=END_INDEX; index++)); do
  mapfile -t values < <(
    python -c '
import pandas as pd
import sys

frame = pd.read_csv(sys.argv[1], dtype=str).fillna("")
row = frame.iloc[int(sys.argv[2])]
columns = [
    "experiment",
    "datasets",
    "profile_table",
    "schema",
    "primary_feature",
    "target_feature",
    "head_label",
    "registry_dataset",
    "head_type",
    "known_parents",
    "align_folds_by_dataset",
]
print("\n".join(row[column] for column in columns))
' "$MANIFEST" "$index"
  )
  EXPERIMENT="${values[0]}"
  DATASETS="${values[1]}"
  PROFILE_TABLE="${values[2]}"
  SCHEMA="${values[3]}"
  PRIMARY_FEATURE="${values[4]}"
  TARGET_FEATURE="${values[5]}"
  HEAD_LABEL="${values[6]}"
  REGISTRY_DATASET="${values[7]}"
  HEAD_TYPE="${values[8]}"
  KNOWN_PARENTS="${values[9]}"
  ALIGN_FOLDS="${values[10]}"
  fold_metrics="${SUITE_ROOT}/results/${EXPERIMENT}/frozen/fold_metrics.csv"

  if [[ -f "$fold_metrics" ]]; then
    completed_folds=$(
      python -c 'import pandas as pd,sys; print(len(pd.read_csv(sys.argv[1])))' \
        "$fold_metrics"
    )
    if [[ "$completed_folds" -eq 10 ]]; then
      echo "Skipping completed experiment ${index}: ${EXPERIMENT}"
      continue
    fi
  fi

  IFS='|' read -r -a DATASET_NAMES <<< "$DATASETS"
  DATASET_ARGS=()
  for dataset in "${DATASET_NAMES[@]}"; do
    DATASET_ARGS+=(--dataset "$dataset")
  done

  KNOWN_PARENT_ARGS=()
  if [[ -n "$KNOWN_PARENTS" ]]; then
    IFS='|' read -r -a PARENT_NAMES <<< "$KNOWN_PARENTS"
    for parent in "${PARENT_NAMES[@]}"; do
      KNOWN_PARENT_ARGS+=(--known-parent "$parent")
    done
  fi
  ALIGN_FOLD_ARGS=()
  if [[ "$ALIGN_FOLDS" == "true" ]]; then
    ALIGN_FOLD_ARGS+=(--align-folds-by-dataset)
  fi

  echo "=== Grade control experiment ${index}: ${EXPERIMENT} ==="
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
    --head-type "$HEAD_TYPE" \
    "${KNOWN_PARENT_ARGS[@]}" \
    "${ALIGN_FOLD_ARGS[@]}" \
    --target-feature "$TARGET_FEATURE" \
    --primary-feature "$PRIMARY_FEATURE" \
    --registry-dataset "$REGISTRY_DATASET"
done

python -m edoctor.compare_grade_control \
  --suite-root "$SUITE_ROOT" \
  --internal-suite "$SOURCE_SUITE"
