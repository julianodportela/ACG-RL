#!/bin/bash
# Supply account/partition with sbatch, from the repository root.
#SBATCH --job-name=acg-calibration-focus
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/calibrate_focused.py \
    --out "${ACG_FOCUSED_OUT:-runs/calibration-focused-${SLURM_JOB_ID}}" "$@"
