#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --partition=common
#SBATCH --error=slurm-logs/edoctor_zeroshot_aggregate_%j.err
#SBATCH --output=slurm-logs/edoctor_zeroshot_aggregate_%j.out
#SBATCH --job-name=edoctor_zeroshot_aggregate

set -euo pipefail
source "${ENV_ROOT:-.venv}/bin/activate"
cd "${PROJECT_ROOT:-$(pwd)}"

SUITE_ROOT="${SUITE_ROOT:-${IMMUVIS_OUTPUT_ROOT:-results}/edoctor_crossdomain}"
python -m edoctor.compare_zeroshot --suite-root "$SUITE_ROOT"
