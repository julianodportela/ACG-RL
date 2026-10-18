#!/bin/bash
#SBATCH --job-name=acg-reward-audit
#SBATCH --account=pi_ref4
#SBATCH --partition=gpu,gpu_h100,gpu_h200,gpu_rtx6000,gpu_b200
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export ACG_INSTALL_TRAIN=1
source scripts/bouchet_setup.sh
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
acg_output="${ACG_AUDIT_ROOT:-runs/reward-audit-20261018}"
case "${1:?Choose audit, ablation, or pilot}" in
    audit)
        python scripts/audit_rollouts.py --data data/calibration-v1/train.jsonl \
            --out "$acg_output/audit" --revision "$ACG_MODEL_REVISION" \
            --max-completion-length 2048 --seed 42
        ;;
    ablation)
        python scripts/prompt_ablation.py --data data/calibration-v1/hard_dev-smoke14.jsonl \
            --out "$acg_output/ablation" --revision "$ACG_MODEL_REVISION" \
            --max-new-tokens 2048 --seed 42 --workers 4
        ;;
    pilot)
        # The operator must verify the reward gate and ablation before this mode.
        python - "$acg_output" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
assert json.loads((root / 'audit/summary.json').read_text())['mixed_group_gate']
assert (root / 'ablation/original.json').is_file()
assert (root / 'ablation/length-matched-v1.json').is_file()
PY
        python scripts/prompt_ablation.py --data data/calibration-v1/hard_dev.jsonl \
            --revision "$ACG_MODEL_REVISION" --max-new-tokens 2048 --seed 42 \
            --prompt-versions original --out "$acg_output/before"
        python scripts/train_grpo.py --data data/calibration-v1/train.jsonl \
            --out "$acg_output/pilot" --revision "$ACG_MODEL_REVISION" \
            --max-completion-length 2048 --steps 20 --seed 42
        python scripts/prompt_ablation.py --data data/calibration-v1/hard_dev.jsonl \
            --model "$acg_output/pilot/adapter" --max-new-tokens 2048 --seed 42 \
            --revision "$ACG_MODEL_REVISION" \
            --prompt-versions original --out "$acg_output/after"
        ;;
    *) echo "Unknown mode" >&2; exit 2 ;;
esac
