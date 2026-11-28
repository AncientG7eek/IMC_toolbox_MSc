#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/edoctor_prepare_%j.err
#SBATCH --output=/home/kacpie/sbatch/edoctor_prepare_%j.out
#SBATCH --job-name=edoctor_prepare

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification
export PYTHONUNBUFFERED=1

BASE_CONFIG="${BASE_CONFIG:-configs/thesis/clinical_benchmark_603_Conv.yaml}"
SUITE_ROOT="${SUITE_ROOT:-results/edoctor_suite}"

python -m edoctor.build_suite \
  --config "$BASE_CONFIG" \
  --output-dir "$SUITE_ROOT"
