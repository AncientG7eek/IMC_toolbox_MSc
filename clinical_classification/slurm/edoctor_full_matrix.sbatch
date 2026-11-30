#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=24:00:00
#SBATCH --partition=common
#SBATCH --error=slurm-logs/edoctor_full_matrix_%j.err
#SBATCH --output=slurm-logs/edoctor_full_matrix_%j.out
#SBATCH --job-name=edoctor_full_matrix

set -euo pipefail
source "${ENV_ROOT:-.venv}/bin/activate"
cd "${PROJECT_ROOT:-$(pwd)}"
export PYTHONUNBUFFERED=1

RESULTS_ROOT="${IMMUVIS_OUTPUT_ROOT:-results}"
INTERNAL_SUITE="${INTERNAL_SUITE:-${RESULTS_ROOT}/edoctor_suite}"
CONTROL_SUITE="${CONTROL_SUITE:-${RESULTS_ROOT}/edoctor_grade_control_aligned}"
EXTERNAL_SUITE="${EXTERNAL_SUITE:-${RESULTS_ROOT}/edoctor_crossdomain}"
ANALYSIS_DIR="${ANALYSIS_DIR:-${RESULTS_ROOT}/edoctor_full_matrix_analysis}"
export INTERNAL_SUITE CONTROL_SUITE EXTERNAL_SUITE

echo "=== Internal Danenberg/CORDS controls ==="
SOURCE_SUITE="$INTERNAL_SUITE" SUITE_ROOT="$CONTROL_SUITE" \
  bash slurm/edoctor_grade_control.sbatch

echo "=== Jackson cross-domain controls ==="
SUITE_ROOT="$EXTERNAL_SUITE" bash slurm/edoctor_zeroshot_run.sbatch

echo "=== Full-matrix patient-level analysis ==="
python -m edoctor.analyze_full_matrix \
  --internal-suite "$INTERNAL_SUITE" \
  --control-suite "$CONTROL_SUITE" \
  --external-suite "$EXTERNAL_SUITE" \
  --output-dir "$ANALYSIS_DIR"

python -m edoctor.analyze_paths \
  --internal-suite "$INTERNAL_SUITE" \
  --control-suite "$CONTROL_SUITE" \
  --external-suite "$EXTERNAL_SUITE" \
  --output-dir "$ANALYSIS_DIR"

echo "=== EDoctor full matrix completed ==="
