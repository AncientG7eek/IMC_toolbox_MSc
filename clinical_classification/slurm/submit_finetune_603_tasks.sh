#!/bin/bash

set -euo pipefail

if [[ -z "${COMET_API_KEY:-}" && ! -f "${HOME}/.comet.config" ]]; then
  echo "Configure Comet through COMET_API_KEY or ~/.comet.config." >&2
  exit 2
fi

cd /home/kacpie/immuvis/code
mkdir -p /home/kacpie/immuvis/slurm-logs

datasets=(danenberg danenberg danenberg danenberg cords cords cords)
features=(Grade ERStatus ERBB2_pos PAM50 Grade Relapse DX.name)
parts_root=/home/kacpie/immuvis/results/603_Conv_finetune_parts

for task_id in 0 1 2 3 4 5 6; do
  dataset="${datasets[task_id]}"
  feature="${features[task_id]}"
  metric_path="${parts_root}/${dataset}__${feature}/finetune/fold_metrics.csv"
  if [[ -f "${metric_path}" ]]; then
    fold_rows="$(python -c "
import pandas as pd
print(len(pd.read_csv('${metric_path}')))
")"
    if [[ "${fold_rows}" -eq 10 ]]; then
      echo "Skipping completed task ${task_id}: ${dataset}/${feature}"
      continue
    fi
  fi

  export TASK_ID="${task_id}"
  export BATCH_SIZE="${BATCH_SIZE:-16}"
  export ENCODER_BATCH_SIZE="${ENCODER_BATCH_SIZE:-${BATCH_SIZE}}"
  export MARKER_BATCH_SIZE="${MARKER_BATCH_SIZE:-4}"
  export MAX_PATCHES="${MAX_PATCHES:-64}"

  job_id="$(
    sbatch --parsable slurm/finetune_603_task_2080ti.sbatch
  )"
  echo "Submitted task ${task_id}: job ${job_id}"

  while squeue -h -j "${job_id}" | grep -q .; do
    date -Is
    squeue -h -j "${job_id}"
    sleep 60
  done

  sleep 5
  state="$(
    sacct -X -n -P -j "${job_id}" -o State |
      head -n 1 |
      cut -d'|' -f1
  )"
  echo "Task ${task_id} finished with state ${state}"
  if [[ "${state}" != "COMPLETED" ]]; then
    exit 1
  fi
done

python scripts/combine_finetune_parts.py \
  --parts-root "${parts_root}" \
  --output-dir /home/kacpie/immuvis/results/603_Conv_finetune \
  --overwrite
