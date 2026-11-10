# Focused calibration after job 32713133

**Completed as job 32720828.** Saved outputs were independently checked. Fresh-puzzle
accuracy was 35/256 with clues versus 32/256 without, with 28/64 mixed clue-bearing groups.
The current next experiment is the [model viability matrix](model-viability-matrix.md).
Commands below preserve this completed protocol for reproduction.

The first screen selected length two, three symbols and repetition allowed. It scored
7/16 (43.75%) on screening puzzles but only 2/16 (12.5%) on reserved puzzles. Half the
four-response groups were mixed in each stage. One easy puzzle supplied four of the
screening successes. The uploaded run archive was independently rescored during review.
This motivates more measurements within that region, not another ACG training comparison.

## Run on the cluster

The setup now contains the reported `unset PYTHONPATH` fix before environment setup.
If that one-line change is still uncommitted on your cluster checkout, preserve it before
pulling (the updated repository already includes the fix):

```bash
git stash push -m "local cluster PYTHONPATH fix" -- scripts/bouchet_setup.sh
git pull --ff-only
sbatch --account=pi_ref4 --partition=gpu scripts/calibrate_focused_bouchet.sbatch
```

The stash keeps a backup of that file's local changes; inspect it if you had other setup
customizations. If your checkout is already clean, just pull and submit. Use your actual
account/partition if different. The wrapper requests one GPU, four CPUs, 64 GB RAM and
up to four hours, and runs the managed environment's Python explicitly.

Results default to `runs/calibration-focused-JOB_ID/`, still ignored by Git.
This orchestration has CPU tests and completed GPU execution in job 32720828.

## Exactly what changes from the first screen

- **Same region:** length 2, alphabet 0/1/2, repeats allowed, clue ceiling 6 and overlap 0.
- **Replay cohort:** all eight frozen training puzzles from that region, including the
  previously easy and failed examples. None are discarded based on their observed scores.
- **Fresh cohort:** 16 deterministic new puzzle IDs, generated before sampling, excluding
  every existing train/development/final-test ID. No final-test model outputs are scored.
- **More responses:** four repetitions of four GRPO samples per puzzle: 16 responses per
  condition for each puzzle, instead of four. No-clue controls are retained.
- **Unchanged model/protocol:** pinned Qwen3-1.7B, original prompt, thinking disabled,
  temperature 1.0, top-p 1.0, no top-k/min-p filtering, dropout disabled, 2,048-token cap.
  Sampling seed 43 and fresh-generation seed 2042 are recorded; this is a new sampled run,
  not an exact replay of the earlier random stream.

The default is **768 completions**: 256 on replay puzzles and 512 on fresh puzzles, counting
both clue-bearing and no-clue conditions. Every GRPO reward group still has four responses;
we repeat groups rather than changing the training group size to sixteen.

The command never calls `train()` or an optimizer update. It does not change the generator,
the solver's reward, or the ACG selection rule. Fresh puzzles are sampled without selecting
for measured model success or forcing the clue categories to be balanced.

## What to read in the results

`report.md` contains separate replay/fresh tables, per-puzzle correctness and mixed groups,
format validity, cap hits, and no-clue comparisons. `summary.json` contains full counts,
descriptive completion-level intervals and costs. Random legal-code guessing averages 1/9.
There are no arbitrary pass/fail thresholds or automatic trainability decisions.

Clue categories are defined from puzzle inputs before any model outputs:

- `zero_feedback_suffices`: zero-exact/zero-misplaced clues alone exclude enough symbols
  to determine the unique code.
- `other_feedback_needed`: those clues alone do not determine the code; additional feedback
  must be interpreted. This label does not isolate one specific reasoning operation.

This comparison helps explain the earlier easy-puzzle effect. It is a descriptive diagnostic,
not a new training objective or a causal experiment on clue type. We also record structural
equivalence under symbol and position renaming. New IDs are not necessarily new structures;
the frozen default plan has seven replay structures and ten fresh structures, with three
fresh puzzles structurally equivalent to replay puzzles. Do not count correlated presentations
or repeated completions as independent new reasoning problems.

The target remains approximately 50% correctness with useful within-prompt variation.
Review the fresh results and the distribution across individual puzzles, not only the pooled
average. No-clue prompts differ in wording/length and remain a diagnostic rather than proof
of reasoning. After reviewing this evidence, the next decision is whether to calibrate
further or run a small ordinary-GRPO learning check. This job does not start either one.

## Saved artifacts and limits

| File | Purpose |
| --- | --- |
| `plan.json` | Frozen cohorts, clue categories, structural IDs, seeds, settings and limits |
| `tasks.jsonl` | Exact puzzle inputs and targets, tagged `calibration` with cohort labels |
| `run_config.json` | Source/model/runtime metadata and effective sampling settings |
| `rollouts.jsonl` | Shared trainer's raw completion/token/reward/advantage journal |
| `samples.jsonl` | Same sampled rows with cohort, condition and repetition labels |
| `summary.json`, `report.md` | Progress and final results, including incomplete/failed status |
| `startup_failure.json` | Model/trainer startup error, if one occurs |

The default sampled-token ceiling is 1,600,000, enough for all 768 responses even at the
default 2,048-token cap. The probing time ceiling is 12,600 seconds after trainer startup.
Time/token limits are checked before each 16-response batch, so one batch can overshoot.
The four-hour Slurm wall time includes setup and initialization too. Partial outputs are
preserved; incomplete sampling exits with code 2. Use a fresh output directory for a retry.

For CPU-only preparation, with the project installed:

```bash
python scripts/calibrate_focused.py --out runs/focused-plan --prepare-only
```

This restores/validates the frozen benchmark inputs and prepares fresh puzzles without
loading a model. An alternate `--benchmarks` location must contain the same frozen manifest;
this follow-up rejects changed benchmarks rather than silently changing the replay puzzles.
Use a different output path for the actual run. In an already allocated
GPU shell with the environment active, the sampling command is:

```bash
python scripts/calibrate_focused.py --out runs/calibration-focused-manual
```

After the run, replace `YOUR_JOB_ID` and package the results for review:

```bash
job_id=YOUR_JOB_ID
tar -czf "calibration-focused-${job_id}.tar.gz" "runs/calibration-focused-${job_id}"
```

Download that archive and attach it to the chat; no result commit or push is needed.
