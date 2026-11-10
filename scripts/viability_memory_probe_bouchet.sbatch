#!/bin/bash
# One bounded A6 batch, not a complete matrix stage. Pass --reference STAGE1_OUT.
#SBATCH --job-name=acg-memory-probe
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/probe_viability_memory.py \
    --out "${ACG_MEMORY_PROBE_OUT:-runs/viability-memory-${SLURM_JOB_ID}}" "$@"
