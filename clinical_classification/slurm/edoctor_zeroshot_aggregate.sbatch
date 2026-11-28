#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/edoctor_zeroshot_aggregate_%j.err
#SBATCH --output=/home/kacpie/sbatch/edoctor_zeroshot_aggregate_%j.out
#SBATCH --job-name=edoctor_zeroshot_aggregate

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

SUITE_ROOT="${SUITE_ROOT:-results/edoctor_zeroshot}"
python -m edoctor.compare_zeroshot --suite-root "$SUITE_ROOT"
