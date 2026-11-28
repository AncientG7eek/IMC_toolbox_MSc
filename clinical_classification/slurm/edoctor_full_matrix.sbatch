#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=24:00:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/edoctor_full_matrix_%j.err
#SBATCH --output=/home/kacpie/sbatch/edoctor_full_matrix_%j.out
#SBATCH --job-name=edoctor_full_matrix

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification
export PYTHONUNBUFFERED=1

echo "=== Internal Danenberg/CORDS controls ==="
bash slurm/edoctor_grade_control.sbatch

echo "=== Jackson cross-domain controls ==="
bash slurm/edoctor_zeroshot_run.sbatch

echo "=== Full-matrix patient-level analysis ==="
python -m edoctor.analyze_full_matrix \
  --internal-suite results/edoctor_suite \
  --control-suite results/edoctor_grade_control_aligned \
  --external-suite results/edoctor_crossdomain \
  --output-dir results/edoctor_full_matrix_analysis

echo "=== EDoctor full matrix completed ==="
