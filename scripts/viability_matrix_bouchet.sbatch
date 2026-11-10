#!/bin/bash
# Submit from the repository root; account/partition can be supplied to sbatch.
#SBATCH --job-name=acg-viability
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/run_viability_matrix.py \
    --out "${ACG_MATRIX_OUT:-runs/viability-${SLURM_JOB_ID}}" "$@"
