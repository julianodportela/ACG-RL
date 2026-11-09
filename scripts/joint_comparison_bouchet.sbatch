#!/bin/bash
#SBATCH --job-name=acg-joint-uniform
#SBATCH --gpus=a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the committed repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
python scripts/run_joint_comparison.py --out "${ACG_RUN_OUT:?Set a fresh directory}" "$@"
