#!/bin/bash

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --qos=kacpie
#SBATCH --partition=common
#SBATCH --error=/home/kacpie/sbatch/jackson_join_diagnostic_%j.err
#SBATCH --output=/home/kacpie/sbatch/jackson_join_diagnostic_%j.out
#SBATCH --job-name=jackson_join_diag

set -euo pipefail
source /home/kacpie/venvs/virtues/bin/activate
cd /home/kacpie/IMC_toolbox_MSc/clinical_classification

python -c '
from pathlib import Path
import pandas as pd

pattern = "ImmuVis-603-beta-768-ma1_train_image_patches_metadata_batch_*.csv"
files = sorted(Path("/raid_encrypted/immucan/embeddings").glob(pattern))
print("metadata files", len(files))
frames = []
for path in files[:3]:
    frame = pd.read_csv(path, usecols=["img_path", "panel"], dtype=str)
    print(path.name, "panels", frame["panel"].value_counts().to_dict())
    jackson = frame[frame["panel"].astype(str).str.contains("jackson", case=False, na=False)]
    if not jackson.empty:
        print(jackson.head(10).to_string(index=False))
    frames.append(frame)
if frames:
    all_frames = pd.concat(frames, ignore_index=True)
    print("combined panels", sorted(all_frames["panel"].dropna().astype(str).unique()))

clinical = pd.read_csv(
    "/home/kacpie/Git/melted_table/results/melted_table.csv",
    usecols=["dataset", "img_name", "feature", "value"],
    chunksize=500000,
    low_memory=False,
)
parts = []
for chunk in clinical:
    selected = chunk[chunk["dataset"].astype(str) == "jackson-basel"]
    if not selected.empty:
        parts.append(selected)
jackson_clinical = pd.concat(parts, ignore_index=True)
print("clinical rows", len(jackson_clinical))
print("clinical img_name examples", jackson_clinical["img_name"].drop_duplicates().head(30).tolist())
print("clinical PID examples", jackson_clinical[jackson_clinical["feature"].astype(str) == "PID"]["value"].drop_duplicates().head(30).tolist())
' 2>&1
