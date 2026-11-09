#!/bin/bash
# Supply your own --account and --partition when submitting.
#SBATCH --job-name=acg-selection-screen
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
python scripts/run_comparison.py --out "${ACG_RUN_OUT:?Set a fresh output directory}" "$@"
