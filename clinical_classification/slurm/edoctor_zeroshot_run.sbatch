#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=10:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/edoctor_zeroshot_run_%j.err
#SBATCH --output=/home/kacpie/sbatch/edoctor_zeroshot_run_%j.out
#SBATCH --job-name=edoctor_zeroshot_run

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification
export PYTHONUNBUFFERED=1

CONFIG="${CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
SUITE_ROOT="${SUITE_ROOT:-results/edoctor_crossdomain}"
MANIFEST="${SUITE_ROOT}/suite_manifest.csv"

python -m edoctor.build_zeroshot \
  --config "$CONFIG" \
  --output-dir "$SUITE_ROOT"

rows=$(python -c 'import pandas as pd,sys; print(len(pd.read_csv(sys.argv[1])))' "$MANIFEST")
START_INDEX="${START_INDEX:-0}"
END_INDEX="${END_INDEX:-$((rows - 1))}"
for ((index=START_INDEX; index<=END_INDEX; index++)); do
  experiment=$(
    python -c '
import pandas as pd
import sys
print(pd.read_csv(sys.argv[1]).iloc[int(sys.argv[2])]["experiment"])
' "$MANIFEST" "$index"
  )
  fold_metrics="${SUITE_ROOT}/results/${experiment}/external_fold_metrics.csv"
  if [[ -f "$fold_metrics" ]]; then
    completed_folds=$(
      python -c 'import pandas as pd,sys; print(len(pd.read_csv(sys.argv[1])))' \
        "$fold_metrics"
    )
    if [[ "$completed_folds" -eq 10 ]]; then
      echo "Skipping completed experiment ${index}: ${experiment}"
      continue
    fi
  fi
  echo "=== Jackson zero-shot experiment ${index}: ${experiment} ==="
  python -m edoctor.zeroshot \
    --config "$CONFIG" \
    --manifest "$MANIFEST" \
    --index "$index" \
    --output-root "$SUITE_ROOT"
done

python -m edoctor.compare_zeroshot --suite-root "$SUITE_ROOT"
