#!/bin/bash
# Override partition/GPU with sbatch flags if gpu_devel is already occupied.
#SBATCH --job-name=acg-qwen17-baseline
#SBATCH --partition=gpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
nvidia-smi
"$ACG_SCRATCH/bootstrap/bin/uv" pip freeze --python "$UV_PROJECT_ENVIRONMENT/bin/python"
acg evaluate --data data/pilot-v1/hard_dev.jsonl --backend hf \
    --model Qwen/Qwen3-1.7B --revision "$ACG_MODEL_REVISION" \
    --output "${1:-runs/qwen-base-hard-dev-${SLURM_JOB_ID}.json}"
