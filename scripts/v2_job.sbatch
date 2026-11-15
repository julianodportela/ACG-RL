#!/bin/bash
# Generic v2 job wrapper. Submit through scripts/v2_launch.py, which forces --account=pi_jks79
# and refuses priority partitions. Requeue-safe: the scripts resume from their run directory.
# Exit status 3 means "stopped cleanly before the time limit": the job requeues itself.
# With ACG_LIVE=1, the live code directory is copied into the run at job start (provenance),
# so fixes made while a job waits in the queue are picked up when it starts.
#SBATCH --account=pi_jks79
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
: "${ACG_CODE:?ACG_CODE must point at a code directory}"
SCR=/nfs/roberts/scratch/pi_jks79/yd456
if [[ "${ACG_LIVE:-0}" == "1" ]]; then
    : "${ACG_RUN:?ACG_RUN is required in live mode}"
    snapshot="$ACG_RUN/code-${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
    cp -r "$ACG_CODE" "$snapshot"
    ACG_CODE=$snapshot
fi
unset PYTHONPATH
export HF_HOME=$SCR/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=$SCR/acg-v2/cache/vllm
export TRITON_CACHE_DIR=$SCR/acg-v2/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$SCR/acg-v2/cache/inductor
export XDG_CACHE_HOME=$SCR/acg-v2/cache/xdg
export FLASHINFER_WORKSPACE_BASE=$SCR/acg-v2/cache VLLM_USE_FLASHINFER_SAMPLER=0
export TMPDIR=/tmp/acg-${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export PYTHONPATH=$ACG_CODE/src PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== host=$(hostname) job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} code=$ACG_CODE $(date) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
set +e
"$SCR/acg-v2/env/bin/python" "$ACG_CODE/scripts/$1" "${@:2}"
status=$?
set -e
if [[ $status -eq 3 ]]; then
    echo "=== $(date) stopped before the time limit: requeueing ${SLURM_JOB_ID} ==="
    scontrol requeue "$SLURM_JOB_ID"
fi
exit $status
