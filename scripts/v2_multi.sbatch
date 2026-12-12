#!/bin/bash
# Run one bash command line per GPU in parallel inside a single allocation.
# ACG_PLAN: file with one command per line; lines may use $PY (python) and $CODE (code dir).
#SBATCH --account=pi_jks79
#SBATCH --open-mode=append
set -uo pipefail
: "${ACG_CODE:?}" "${ACG_PLAN:?}"
SCR=/nfs/roberts/scratch/pi_jks79/yd456
snapshot="$(dirname "$ACG_PLAN")/code-${SLURM_JOB_ID}"
cp -r "$ACG_CODE" "$snapshot"
unset PYTHONPATH
export HF_HOME=$SCR/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=$SCR/acg-v2/cache/vllm
export TRITON_CACHE_DIR=$SCR/acg-v2/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$SCR/acg-v2/cache/inductor
export XDG_CACHE_HOME=$SCR/acg-v2/cache/xdg
export FLASHINFER_WORKSPACE_BASE=$SCR/acg-v2/cache VLLM_USE_FLASHINFER_SAMPLER=0
export PY=$SCR/acg-v2/env/bin/python CODE=$snapshot
export PYTHONPATH=$snapshot/src PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "=== host=$(hostname) job=${SLURM_JOB_ID} $(date) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
i=0
pids=()
while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    log="${ACG_PLAN%.*}.gpu${i}.log"
    (export CUDA_VISIBLE_DEVICES=$i TMPDIR=/tmp/acg-${SLURM_JOB_ID}-gpu$i; mkdir -p "$TMPDIR"; bash -c "$line") >>"$log" 2>&1 &
    pids+=($!)
    echo "gpu$i pid $! -> $log"
    i=$((i + 1))
done <"$ACG_PLAN"
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "=== all GPU processes finished status=$status $(date) ==="
exit $status
