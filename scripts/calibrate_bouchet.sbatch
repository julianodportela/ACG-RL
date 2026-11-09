#!/bin/bash
# Submit from the repository root; supply your account/partition with sbatch.
#SBATCH --job-name=acg-calibration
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
python scripts/calibrate_solver.py \
    --out "${ACG_CALIBRATION_OUT:-runs/calibration-${SLURM_JOB_ID}}" "$@"
