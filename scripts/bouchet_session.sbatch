#!/bin/bash
# One worker serializes evaluations and retains the loaded model between runs.
#SBATCH --job-name=acg-qwen17-session
#SBATCH --partition=gpu,gpu_h100,gpu_h200,gpu_rtx6000,gpu_b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python scripts/evaluate_bouchet.py --serve
