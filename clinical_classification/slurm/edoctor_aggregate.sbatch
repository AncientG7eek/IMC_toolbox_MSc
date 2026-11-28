#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/edoctor_aggregate_%j.err
#SBATCH --output=/home/kacpie/sbatch/edoctor_aggregate_%j.out
#SBATCH --job-name=edoctor_aggregate

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

SUITE_ROOT="${SUITE_ROOT:-results/edoctor_suite}"
REGISTRY="${REGISTRY:-${SUITE_ROOT}/experiment_registry.csv}"
SUMMARIES_DIR="${SUMMARIES_DIR:-${SUITE_ROOT}}"

python src/results/experiment_summary.py \
  --results-dir "${SUITE_ROOT}/results" \
  --registry "$REGISTRY" \
  --summaries-dir "$SUMMARIES_DIR"

python -m edoctor.compare \
  --suite-root "$SUITE_ROOT"

python -m edoctor.plot_internal \
  --suite-root "$SUITE_ROOT"
