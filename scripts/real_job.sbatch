#!/bin/bash
# Job wrapper for the real-data experiments. Submit through scripts/real_launch.py, which forces
# --account=pi_jks79 and refuses priority partitions. Requeue-safe: scripts resume from their run
# directory; exit status 3 means "stopped cleanly before the time limit" and the job requeues itself.
#SBATCH --account=pi_jks79
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
: "${ACG_CODE:?ACG_CODE must point at a code directory}"
SCR=/nfs/roberts/scratch/pi_jks79/yd456
unset PYTHONPATH
export HF_HOME=$SCR/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=$SCR/acg-v2/cache/xdg
export FLASHINFER_WORKSPACE_BASE=$SCR/acg-v2/cache VLLM_USE_FLASHINFER_SAMPLER=0
export TMPDIR=/tmp/acg-${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export PYTHONPATH=$ACG_CODE/src:$SCR/acg-real/pydeps PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== host=$(hostname) job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} code=$ACG_CODE $(date) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
set +e
"$SCR/acg-v2/env/bin/python" "$ACG_CODE/scripts/$1" "${@:2}"
status=$?
set -e
rm -rf "$TMPDIR" || true
if [[ $status -eq 3 ]]; then
    echo "=== $(date) stopped before the time limit: requeueing ${SLURM_JOB_ID} ==="
    scontrol requeue "$SLURM_JOB_ID"
fi
exit $status
