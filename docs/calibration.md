# Find a starting configuration for GRPO

**Initial screen, completed as job 32713133.** The reviewed result was 43.75% screening
accuracy versus 12.5% reserved-puzzle accuracy in the selected region. Use the
[focused follow-up](calibration-focused.md) for the current next run. This page retains the
original screen's command and protocol for reproduction.

The immediate experiment compares **task configurations**, using the actual shared GRPO
generation/scoring method with no optimizer updates. Its objective is a region near 50%
sampled correctness with frequent within-prompt mixed rewards. It does not run an ACG
comparison or prove that subsequent training will generalize.

## Run on Bouchet

After these implementation changes are present in a committed cluster checkout, submit from
the repository root (use your actual account/partition if different):

```bash
sbatch --account=pi_ref4 --partition=gpu scripts/calibrate_bouchet.sbatch
```

The wrapper requests one GPU, four CPUs, 64 GB RAM and up to four hours. It uses the existing
Bouchet environment setup and enables the training dependencies. Results default to
`runs/calibration-JOB_ID/`. Setup downloads may take time if scratch is empty; prepare the
environment before allocation when practical. This command does not start solver training.

For a shell that already has an allocated GPU and the project/training environment active:

```bash
python scripts/calibrate_solver.py --out runs/calibration-s42
```

The source and inputs are recorded. Commit changes before the run so provenance is reviewable.
This command has now completed on the cluster, and all 256 saved records were independently
checked during review. The run recorded a dirty checkout without identifying changed files,
so exact source equivalence to its recorded commit remains a provenance limitation.

## What the command compares

1. Restore the frozen calibration-v1 inputs from the checksummed repository bundle if missing.
   Refuse to overwrite any differing local input. Validate all benchmark splits and isolate train.
2. Reserve four screening and four confirmation TRAIN puzzles per configuration, before scoring.
   The default dataset has seven configurations and eight training puzzles in each.
3. For each configuration, sample four completions per screening puzzle with the real trainer
   sampler. Compare the original clue-bearing prompt with a no-clue control on the same targets.
4. Put configurations with observed mixed groups first, rank by distance from 50% accuracy,
   and break ties using mixed groups per generated token. Save the choice before confirmation.
5. Evaluate only that selected configuration on its four reserved confirmation puzzles, with
   the same clue/control conditions. Do not rerank using confirmation outcomes.

Defaults produce **up to 256 completions**: 224 screening/control completions and 32 confirmation/
control completions if any configuration has mixed rewards. If none does, stop after screening.
`--rounds 2` repeats four-sample groups for each puzzle, doubling the maximum
number. The per-prompt results reveal whether an apparent 50% average hides always-right
and always-wrong puzzles.

The model is the pinned Qwen3-1.7B base; thinking is disabled. Default sampling matches current
training: temperature 1.0, top-p 1.0, no top-k/min-p filtering, original prompt, 2,048-token cap,
and dropout disabled. It builds the same audited trainer used by training but never calls
`train()` or an optimizer step. The no-clue condition explicitly asks for a legal guess and
does not falsely assert that a unique solution can be inferred without clues.

## Outputs and interpretation

| File | Contents |
| --- | --- |
| `plan.json` | Frozen partitions/targets, input hash, sampling settings, ranking and limits |
| `run_config.json` | Shared trainer/runtime provenance, effective sampling, calibration prompt version |
| `rollouts.jsonl` | Shared sampler's raw completions, token IDs, rewards and actual advantages |
| `samples.jsonl` | Rows labeled by stage, condition and repetition; failed checks mark the run failed |
| `selection.json` | Ranking and chosen configuration, saved before confirmation |
| `summary.json` | Progress/final status, ranking, confirmation and costs |
| `report.md` | Readable comparison table and next-step evidence |
| `startup_failure.json` | Error if model/trainer startup failed before sampling |

Inspect `report.md` and `summary.json`. Reports are updated after each complete generation
batch; the final summary distinguishes completed, incomplete and failed runs. A completed
screen can legitimately find **no promising configuration**.

There are no arbitrary pass/fail thresholds for accuracy, formatting or truncation, and no
automatic declaration of trainability. Review how close sampled correctness is to 50%,
how often groups mix correct and incorrect outputs, and whether clue-bearing performance
exceeds the no-clue and random-guess references. Reserved-puzzle confirmation is reported
separately. `ready_for_training` remains null: this command gathers evidence for our next
decision instead of making that decision or starting a training run.

These tiny sets cannot establish reasoning or trainability. No-clue prompts differ in wording
and length, and completion-level Wilson intervals do not account for correlated puzzle
structures or adaptive selection. Confirmation puzzles are different training rows, not an
independent final-test estimate; symbol/position symmetries may remain. Inspect raw successes
and repeat promising findings before claiming clue use. The next experiment after a promising
screen is a small static/uniform GRPO learning check on that region with separate development
evaluation, not an automatic large adaptive study.

If the screen finds no candidate, use the table to identify whether difficulty, formatting,
truncation or clue-blind guessing dominates. Adjust one task/protocol factor and version a new
screen. The existing dataset is only the initial search space; the command does not guarantee
that a near-50% configuration exists in it.

## Limits and follow-up screens

`--max-sampled-tokens` defaults to 600,000 and includes both clues and controls, including
wrong, invalid and capped generations. `--max-seconds` defaults to 12,600 probing seconds
after trainer initialization. Limits are checked before each 16-completion batch, so cost/time
can overshoot by one batch. The Slurm wall-time limit also includes setup and initialization.
Stopping early yields an incomplete report and exit code 2; never treat a partial screen as
a selected winner. Startup/sampling failures remain in the run's output/logs. No resume is
implemented; use a fresh output directory for retries and retain the failed run's cost.

Useful separate, predeclared follow-ups inside an allocated GPU shell:

```bash
# Same task partitions, another sampling seed (correlated puzzles, not fresh data).
python scripts/calibrate_solver.py --out runs/calibration-s43 --seed 43

# Separate formatting protocol; do not pool it with the original prompt.
python scripts/calibrate_solver.py --out runs/calibration-matched \
  --prompt-version length-matched-v1
```

If a revised prompt is adopted, subsequent training must use that same prompt protocol;
the existing general training entrypoint still renders the original prompt by default.
Thinking-mode ablations are outside this command. A larger/custom search space can be supplied
with `--benchmarks PATH`; it needs a valid manifest and all four disjoint splits, with at least
eight distinct train puzzles per configuration. Do not force duplicate examples into tiny spaces.

For CPU-only plan validation before requesting a GPU:

```bash
python scripts/calibrate_solver.py --out runs/calibration-plan --prepare-only
```

This restores/validates inputs and freezes partitions without importing model dependencies.
Use a different output directory for the actual sampling run.
