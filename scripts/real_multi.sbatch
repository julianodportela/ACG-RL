#!/bin/bash
# Several training runs inside one multi-GPU job: one worker per allocated GPU, each working through a queue file
# ($ACG_QUEUE.g0, $ACG_QUEUE.g1, ...; one run name per line, re-read before every run so entries can be appended while
# the job is running). A run directory must contain code/ (snapshot made by scripts/real_launch.py) and cmd.txt (one
# training argument per line). Finished runs (DONE) are skipped; a run that stops before the time limit (exit 3)
# requeues the whole job, and every run resumes from its own directory.
#SBATCH --account=pi_jks79
#SBATCH --requeue
#SBATCH --open-mode=append
set -uo pipefail
: "${ACG_QUEUE:?ACG_QUEUE must be the prefix of the queue files}"
SCR=/nfs/roberts/scratch/pi_jks79/yd456
R=$SCR/acg-real/runs
unset PYTHONPATH
export HF_HOME=$SCR/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=$SCR/acg-v2/cache/xdg
export FLASHINFER_WORKSPACE_BASE=$SCR/acg-v2/cache VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== host=$(hostname) job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} gpus=${CUDA_VISIBLE_DEVICES:-none} $(date) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES}"

worker() {  # $1 = slot index, $2 = GPU id
    local slot=$1 gpu=$2 status name cand run code failed=" "
    while true; do
        name=""
        while read -r cand; do
            [[ -z "$cand" || "$cand" == \#* ]] && continue
            [[ -f "$R/$cand/DONE" || "$failed" == *" $cand "* ]] && continue
            name=$cand; break
        done < "$ACG_QUEUE.g$slot"
        if [[ -z "$name" ]]; then echo "slot $slot: queue empty $(date)"; return 0; fi
        run=$R/$name; code=$run/code
        if [[ ! -f "$run/cmd.txt" || ! -d "$code" ]]; then echo "slot $slot: $name is not prepared"; failed+="$name "; continue; fi
        mapfile -t ARGS < "$run/cmd.txt"
        echo "slot $slot gpu $gpu: starting $name $(date)"
        (
            export CUDA_VISIBLE_DEVICES=$gpu TMPDIR=/tmp/acg-${SLURM_JOB_ID}-$slot
            export PYTHONPATH=$code/src:$SCR/acg-real/pydeps ACG_CODE=$code ACG_RUN=$run
            mkdir -p "$TMPDIR"
            echo "=== host=$(hostname) job=${SLURM_JOB_ID} slot=$slot gpu=$gpu code=$code $(date) ===" >> "$run/slurm-${SLURM_JOB_ID}.out"
            "$SCR/acg-v2/env/bin/python" "$code/scripts/real_train.py" "${ARGS[@]}" >> "$run/slurm-${SLURM_JOB_ID}.out" 2>&1
        )
        status=$?
        rm -rf "/tmp/acg-${SLURM_JOB_ID}-$slot" || true
        echo "slot $slot: $name exited with status $status $(date)"
        if [[ $status -eq 3 ]]; then return 3; fi
        if [[ $status -ne 0 ]]; then failed+="$name "; fi
    done
}

pids=()
for i in "${!GPUS[@]}"; do worker "$i" "${GPUS[$i]}" & pids+=($!); done
requeue=0
for p in "${pids[@]}"; do wait "$p"; [[ $? -eq 3 ]] && requeue=1; done
if [[ $requeue -eq 1 ]]; then
    echo "=== $(date) stopped before the time limit: requeueing ${SLURM_JOB_ID} ==="
    scontrol requeue "$SLURM_JOB_ID"
fi
exit 0
