# Truncation-masking ablation (Phase 4a)

Status: ready to run on Bouchet once data/benchmark-v2 merges.

## Why

The screen showed accuracy among *finished* responses is 89-100% in every
cell: difficulty lives in completing within the cap, not in deduction. Reward
variance is dominated by correct-vs-capped groups, so capped rollouts are the
largest single gradient source — the same mechanism that kept the v1 dev gain
from transferring. This ablation decides whether capped completions train the
model (status quo) or are excluded from the loss.

## Design

Two `train_curriculum.py` arms, identical except one flag:

| Arm | GRPOConfig.mask_truncated_completions |
| --- | --- |
| `plain` | `False` (status quo) |
| `masked` | `True` (capped rollouts dropped from the loss) |

- `--strategy uniform --data-mode fixed-pool` on `data/benchmark-v2`: same
  puzzles, no selector confound. Uniform arms ignore selector feedback, so no
  `--feedback-tasks` is passed.
- 10 optimizer steps (2 blocks of 5), pinned base, identical seeds, constant
  lr — pilot scale, chosen because v1 needed ~10 updates to move dev.
- `--max-completion-length 16384`, the frozen v2 cap: the 16k probe showed
  frontier cells are cap-starved at 8192 but trainable at 16384. The CLI cap
  now flows into the versioned protocol, so each run's protocol_sha256 is
  honest about its cap.
- Dev paired evaluation at baseline and final comes from the controller;
  evaluation still counts capped completions as failures.

## Decision rule (predeclared)

Adopt masking for the real comparison if the masked arm's dev paired gain is
not worse than the plain arm's **and** the fraction of failures that are
truncations drops. Reject masking if dev gain regresses. Report both arms'
paired reports, cap rates and informative-group rates either way.

## Run

```bash
sbatch --account=pi_ref4 scripts/mask_ablation_bouchet.sbatch
```

The script pins `--partition=gpu_h200 --gpus=h200:1` itself: at the 16384 cap
the loss's fp32 logits need ~38 GiB per micro-batch, which only the H200
nodes fit without changing the training objective.

Output: `runs/mask-ablation-$SLURM_JOB_ID/{plain,masked}/` with the standard
run bundle (run_config.json, rollouts.jsonl, evaluations/, summary.json).
Extra `train_curriculum.py` args pass through to both arms.
