#!/bin/bash
# Supply account/partition with sbatch, from the repository root.
# Phase 4a: plain GRPO vs GRPO with capped completions masked from the loss.
# Two uniform fixed-pool arms on data/benchmark-v2, identical seeds, 10 steps.
#SBATCH --job-name=acg-mask-ablation
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
OUT="${ACG_ABLATION_OUT:-runs/mask-ablation-${SLURM_JOB_ID}}"
mkdir -p "$OUT"
ARM_ARGS=(
    --benchmarks data/benchmark-v2
    --strategy uniform
    --data-mode fixed-pool
    --steps 10
    --steps-per-block 5
    --max-completion-length 16384
    --evaluation-samples 4
    # 160 completions worst-case at the cap is ~2.6M tokens; keep the budget
    # non-binding so both arms run the full 10 steps.
    --target-completion-tokens 3000000
)
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/train_curriculum.py \
    --out "$OUT/plain" "${ARM_ARGS[@]}" "$@"
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/train_curriculum.py \
    --out "$OUT/masked" "${ARM_ARGS[@]}" --mask-truncated-completions "$@"
