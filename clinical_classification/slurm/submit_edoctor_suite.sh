#!/bin/bash

set -euo pipefail
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

BASE_CONFIG="${BASE_CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
SUITE_ROOT="${SUITE_ROOT:-results/edoctor_suite}"

export BASE_CONFIG SUITE_ROOT

MANIFEST="${SUITE_ROOT}/suite_manifest.csv"
DEPENDENCY_ARGS=()

if [[ -f "$MANIFEST" && "${FORCE_PREPARE:-0}" != "1" ]]; then
  echo "Using existing prepared suite: ${MANIFEST}"
else
  prepare_id=$(sbatch --parsable slurm/edoctor_prepare.sbatch)
  prepare_id=${prepare_id%%;*}
  echo "Preparation job: ${prepare_id}"
  DEPENDENCY_ARGS=(--dependency="afterok:${prepare_id}")
fi

run_first=$(
  START_INDEX=0 END_INDEX=8 \
    sbatch --parsable \
      "${DEPENDENCY_ARGS[@]}" \
      slurm/edoctor_suite_serial.sbatch
)
run_first=${run_first%%;*}
echo "Experiment job 0-8: ${run_first}"

run_second=$(
  START_INDEX=9 END_INDEX=17 \
    sbatch --parsable \
      --dependency="afterany:${run_first}" \
      slurm/edoctor_suite_serial.sbatch
)
run_second=${run_second%%;*}
echo "Experiment job 9-17: ${run_second}"

aggregate_id=$(
  sbatch --parsable \
    --dependency="afterok:${run_first}:${run_second}" \
    slurm/edoctor_aggregate.sbatch
)
aggregate_id=${aggregate_id%%;*}
echo "Aggregation job: ${aggregate_id}"
