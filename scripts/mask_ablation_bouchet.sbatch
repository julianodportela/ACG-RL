#!/bin/bash
# Supply account/partition with sbatch, from the repository root.
# Phase 4a: plain GRPO vs GRPO with capped completions masked from the loss.
# Two uniform fixed-pool arms on data/benchmark-v2, identical seeds, 10 steps.
# Requeue-safe: a deadline stop exits 3 and the job requeues itself; on restart,
# completed arms are skipped and the interrupted arm restarts from scratch
# (curriculum runs do not support mid-run resume yet).
#SBATCH --job-name=acg-mask-ablation
# The bnpo loss materializes fp32 logits for a micro-batch of 4 sequences;
# at the 16k cap that is ~38 GiB alone, so the run needs an H200 (~141 GiB)
# rather than changing the objective via a smaller micro-batch. H200 nodes
# live in the gpu_h200 partition on Bouchet, so submit with
# --partition=gpu_h200 (or accept this default).
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
SCRIPT_ARGS=("$@")
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
OUT="${ACG_ABLATION_OUT:-runs/mask-ablation-${SLURM_JOB_ID}}"
mkdir -p "$OUT/code"
# Provenance: snapshot the exact code this job runs (the clean-tree guard in
# train_curriculum.py makes HEAD equal to the working tree).
git archive HEAD | tar -x -C "$OUT/code"

# Stop each arm at a clean boundary ACG_REQUEUE_RESERVE seconds (default 45 min)
# before the Slurm time limit so the checkpoint machinery finishes in time.
DEADLINE_ARGS=()
JOB_END=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
if [[ -n "$JOB_END" && "$JOB_END" != "N/A" && "$JOB_END" != "UNKNOWN" ]]; then
    END_EPOCH=$(date -d "$JOB_END" +%s 2>/dev/null || echo 0)
    if [[ "$END_EPOCH" -gt 0 ]]; then
        DEADLINE_ARGS=(--deadline $((END_EPOCH - ${ACG_REQUEUE_RESERVE:-2700})))
    fi
fi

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

run_arm() {
    name="$1"
    shift
    dir="$OUT/$name"
    # Summaries also exist for deadline-stopped and failed arms: skip only a
    # run whose recorded status is "completed".
    if [[ -f "$dir/curriculum_summary.json" ]] && "$UV_PROJECT_ENVIRONMENT/bin/python" -c \
        'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("status") == "completed" else 1)' \
        "$dir/curriculum_summary.json"; then
        echo "=== arm $name already finished; skipping ==="
        return 0
    fi
    if [[ -d "$dir" ]]; then
        mv "$dir" "${dir}.incomplete-${SLURM_JOB_ID}-r${SLURM_RESTART_COUNT:-0}"
    fi
    set +e
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/train_curriculum.py \
        --out "$dir" "${ARM_ARGS[@]}" "${DEADLINE_ARGS[@]}" "$@" "${SCRIPT_ARGS[@]}"
    status=$?
    set -e
    if [[ $status -eq 3 ]]; then
        echo "=== deadline reached during arm $name; requeueing ${SLURM_JOB_ID} ==="
        scontrol requeue "$SLURM_JOB_ID"
        exit 3
    fi
    return $status
}

run_arm plain
run_arm masked --mask-truncated-completions
