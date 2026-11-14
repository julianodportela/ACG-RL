#!/bin/bash
# Supply account/partition with sbatch, from the repository root.
#SBATCH --job-name=acg-screen-grid
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/screen_grid.py \
    --out "${ACG_SCREEN_OUT:-runs/screen-grid-${SLURM_JOB_ID}}" "$@"
