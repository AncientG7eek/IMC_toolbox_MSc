#!/bin/bash

set -euo pipefail
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

export CONFIG="${CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
export SUITE_ROOT="${SUITE_ROOT:-results/edoctor_crossdomain}"

prepare_id=$(sbatch --parsable slurm/edoctor_zeroshot_prepare.sbatch)
prepare_id=${prepare_id%%;*}
echo "Zero-shot preparation: ${prepare_id}"

run_id=$(
  sbatch --parsable \
    --dependency="afterok:${prepare_id}" \
    slurm/edoctor_zeroshot_run.sbatch
)
run_id=${run_id%%;*}
echo "Zero-shot run: ${run_id}"
