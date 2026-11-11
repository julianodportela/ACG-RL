#!/bin/bash
# Learning command and allocation rationale: docs/solver-pilot-v3.md.
# Main run requires --train --max-seconds N and an appropriate Slurm --time override.
#SBATCH --job-name=acg-solver-pilot
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/run_solver_pilot.py \
    --out "${ACG_PILOT_OUT:-runs/solver-pilot-${SLURM_JOB_ID}}" "$@"
