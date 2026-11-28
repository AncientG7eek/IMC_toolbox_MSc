#!/bin/bash

set -euo pipefail

if [[ -z "${COMET_API_KEY:-}" && ! -f "${HOME}/.comet.config" ]]; then
  echo "Configure Comet through COMET_API_KEY or ~/.comet.config." >&2
  exit 2
fi

cd /home/kacpie/immuvis/code
mkdir -p /home/kacpie/immuvis/slurm-logs

srun_args=(
  --partition=common
  --account=mim
  --qos=kacpie_common
  --gres=gpu:rtx_2080_ti:1
  --cpus-per-task=8
  --mem=32G
)

datasets=(danenberg danenberg danenberg danenberg cords cords cords)
features=(Grade ERStatus ERBB2_pos PAM50 Grade Relapse DX.name)
parts_root=/home/kacpie/immuvis/results/603_Conv_finetune_parts
batch_size="${BATCH_SIZE:-16}"
encoder_batch_size=8
marker_batch_size="${MARKER_BATCH_SIZE:-4}"
max_patches="${MAX_PATCHES:-64}"

if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  smoke_output="/home/kacpie/immuvis/results/finetune_smoke_fp32_$(date +%Y%m%d_%H%M%S)"
  smoke_passed=0
  for candidate_spec in 16:4:64 16:2:64 8:2:64 4:2:64 2:1:64 2:1:48 1:1:48 1:1:32 1:1:16; do
    IFS=: read -r candidate candidate_markers candidate_patches <<< "${candidate_spec}"
    candidate_encoder=$(( candidate < 8 ? candidate : 8 ))
    smoke_log="/home/kacpie/immuvis/slurm-logs/finetune_smoke_b${candidate}_m${candidate_markers}_p${candidate_patches}_$(date +%Y%m%d_%H%M%S).log"
    echo "Running FP32 smoke with batch=${candidate} markers=${candidate_markers} patches=${candidate_patches}"
    export SMOKE_BATCH_SIZE="${candidate}"
    export SMOKE_ENCODER_BATCH_SIZE="${candidate_encoder}"
    export SMOKE_MARKER_BATCH_SIZE="${candidate_markers}"
    export SMOKE_MAX_PATCHES="${candidate_patches}"
    export SMOKE_OUTPUT_DIR="${smoke_output}"
    set +e
    srun "${srun_args[@]}" \
      --time=03:00:00 \
      bash slurm/finetune_603_smoke_2080ti.sbatch \
      2>&1 | tee "${smoke_log}"
    smoke_status="${PIPESTATUS[0]}"
    set -e

    if [[ "${smoke_status}" -eq 0 ]]; then
      batch_size="${candidate}"
      encoder_batch_size="${candidate_encoder}"
      marker_batch_size="${candidate_markers}"
      max_patches="${candidate_patches}"
      smoke_passed=1
      break
    fi
    if grep -qiE 'out of memory|cuda oom' "${smoke_log}"; then
      echo "OOM with batch=${candidate} markers=${candidate_markers} patches=${candidate_patches}; retrying smaller."
      continue
    fi
    echo "Smoke failed for a non-OOM reason." >&2
    exit 1
  done
  if [[ "${smoke_passed}" -ne 1 ]]; then
    echo "All smoke batch sizes failed." >&2
    exit 1
  fi

  python - "${smoke_output}" <<'PY'
import math
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1]) / "finetune"
metrics = root / "fold_metrics.csv"
frame = pd.read_csv(metrics)
if len(frame) != 2:
    raise SystemExit(f"Expected two smoke folds, found {len(frame)}")
for path in sorted(root.glob("*/fold_*_history.csv")):
    history = pd.read_csv(path)
    if len(history) != 3:
        raise SystemExit(f"Expected three epochs in {path}")
    if not all(math.isfinite(value) for value in history["train_loss"]):
        raise SystemExit(f"Non-finite train loss in {path}")
print("Smoke validation passed")
PY
fi

export BATCH_SIZE="${batch_size}"
export ENCODER_BATCH_SIZE="${encoder_batch_size}"
export MARKER_BATCH_SIZE="${marker_batch_size}"
export MAX_PATCHES="${max_patches}"

for task_id in 0 1 2 3 4 5 6; do
  dataset="${datasets[task_id]}"
  feature="${features[task_id]}"
  metric_path="${parts_root}/${dataset}__${feature}/finetune/fold_metrics.csv"
  if [[ -f "${metric_path}" ]]; then
    rows="$(python -c "import pandas as pd; print(len(pd.read_csv('${metric_path}')))")"
    if [[ "${rows}" -eq 10 ]]; then
      echo "Skipping completed endpoint ${task_id}: ${dataset}/${feature}"
      continue
    fi
  fi

  log="/home/kacpie/immuvis/slurm-logs/finetune_${task_id}_${dataset}_${feature}_$(date +%Y%m%d_%H%M%S).log"
  echo "Starting endpoint ${task_id}: ${dataset}/${feature}"
  export TASK_ID="${task_id}"
  export BATCH_SIZE="${BATCH_SIZE}"
  export ENCODER_BATCH_SIZE="${ENCODER_BATCH_SIZE}"
  export MARKER_BATCH_SIZE="${MARKER_BATCH_SIZE}"
  export MAX_PATCHES="${MAX_PATCHES}"
  set +e
  srun "${srun_args[@]}" \
    --time=16:00:00 \
    bash slurm/finetune_603_task_2080ti.sbatch \
    2>&1 | tee "${log}"
  status="${PIPESTATUS[0]}"
  set -e
  if [[ "${status}" -ne 0 ]]; then
    echo "Endpoint ${task_id} failed with status ${status}. See ${log}" >&2
    exit "${status}"
  fi
done

python scripts/combine_finetune_parts.py \
  --parts-root "${parts_root}" \
  --output-dir /home/kacpie/immuvis/results/603_Conv_finetune \
  --overwrite
