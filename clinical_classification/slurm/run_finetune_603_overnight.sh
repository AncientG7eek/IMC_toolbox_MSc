#!/bin/bash

set -euo pipefail

if [[ -z "${COMET_API_KEY:-}" && ! -f "${HOME}/.comet.config" ]]; then
  echo "Configure Comet through COMET_API_KEY or ~/.comet.config." >&2
  exit 2
fi

cd /home/kacpie/immuvis/code
mkdir -p /home/kacpie/immuvis/slurm-logs

wait_for_job() {
  local job_id="$1"
  while squeue -h -j "${job_id}" | grep -q .; do
    date -Is
    squeue -h -j "${job_id}"
    sleep 60
  done
  sleep 5
  sacct -X -n -P -j "${job_id}" -o State |
    head -n 1 |
    cut -d'|' -f1
}

if [[ "${SKIP_SMOKE:-0}" != "1" ]]; then
  smoke_output="/home/kacpie/immuvis/results/finetune_smoke_fp32_$(date +%Y%m%d_%H%M%S)"
  chosen_batch=""
  chosen_encoder_batch=""
  chosen_markers=""
  chosen_max_patches=""

  for candidate in 16:4:64 16:2:64 8:2:64 4:2:64 2:1:64 2:1:48 1:1:48 1:1:32 1:1:16; do
    IFS=: read -r batch_size marker_batch max_patches <<< "${candidate}"
    encoder_batch_size=$(( batch_size < 8 ? batch_size : 8 ))
    smoke_log="/home/kacpie/immuvis/slurm-logs/finetune_603_smoke_b${batch_size}_m${marker_batch}_p${max_patches}.log"
    export SMOKE_BATCH_SIZE="${batch_size}"
    export SMOKE_ENCODER_BATCH_SIZE="${encoder_batch_size}"
    export SMOKE_MARKER_BATCH_SIZE="${marker_batch}"
    export SMOKE_MAX_PATCHES="${max_patches}"
    export SMOKE_OUTPUT_DIR="${smoke_output}"
    job_id="$(
      sbatch --parsable slurm/finetune_603_smoke_2080ti.sbatch
    )"
    echo "Submitted smoke batch=${batch_size} encoder_batch=${encoder_batch_size} markers=${marker_batch} patches=${max_patches}: job ${job_id}"
    state="$(wait_for_job "${job_id}")"
    echo "Smoke batch=${batch_size} encoder_batch=${encoder_batch_size} markers=${marker_batch} patches=${max_patches} finished with state ${state}"

    job_out="/home/kacpie/immuvis/slurm-logs/finetune_603_smoke_${job_id}.out"
    job_err="/home/kacpie/immuvis/slurm-logs/finetune_603_smoke_${job_id}.err"
    cp "${job_out}" "${smoke_log}"
    cp "${job_err}" "${smoke_log}.err" 2>/dev/null || true

    if [[ "${state}" == "COMPLETED" ]]; then
      chosen_batch="${batch_size}"
      chosen_encoder_batch="${encoder_batch_size}"
      chosen_markers="${marker_batch}"
      chosen_max_patches="${max_patches}"
      break
    fi

    if grep -qiE 'out of memory|cuda oom' "${job_out}" "${job_err}" 2>/dev/null; then
      echo "Smoke failed due to OOM; retrying with a smaller batch."
      continue
    fi

    echo "Smoke failed for a non-OOM reason. Stopping." >&2
    exit 1
  done

  if [[ -z "${chosen_batch}" ]]; then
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
if not metrics.exists():
    raise SystemExit(f"Missing smoke fold metrics: {metrics}")

frame = pd.read_csv(metrics)
if len(frame) != 2:
    raise SystemExit(f"Expected two smoke folds, found {len(frame)}")
if not frame["duration_seconds"].notna().all():
    raise SystemExit("Smoke fold durations are missing")

for path in sorted(root.glob("*/fold_*_history.csv")):
    history = pd.read_csv(path)
    if len(history) != 3:
        raise SystemExit(f"Expected three epochs in {path}")
    if not all(math.isfinite(value) for value in history["train_loss"]):
        raise SystemExit(f"Non-finite train loss in {path}")
    if not all(math.isfinite(value) for value in history["monitor_loss"]):
        raise SystemExit(f"Non-finite monitor loss in {path}")
    if not history["epoch_seconds"].notna().all():
        raise SystemExit(f"Missing epoch timing in {path}")

print("Smoke validation passed:", root)
print(frame[["fold", "macro_f1", "duration_seconds"]].to_string(index=False))
PY

  export BATCH_SIZE="${chosen_batch}"
  export ENCODER_BATCH_SIZE="${chosen_encoder_batch}"
  export MARKER_BATCH_SIZE="${chosen_markers}"
  export MAX_PATCHES="${chosen_max_patches}"
  echo "Using batch=${chosen_batch}, encoder_batch=${chosen_encoder_batch}, markers=${chosen_markers}, patches=${chosen_max_patches}."
fi

bash slurm/submit_finetune_603_tasks.sh
