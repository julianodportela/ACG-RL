# Ordinary GRPO solver pilot, version 2

This page records the completed preflight and prompt-check protocol. The current
learning experiment is [the ten-update pilot v3](solver-pilot-v3.md). Historical v2
preflight/training commands require `--config configs/solver-pilot-v2.json` now that
the runner defaults to v3 for learning. `--prompt-check` selects its historical v2 config.

The one-update GPU preflight completed on an L40S in job 32830003. Its four training
groups included three mixed-reward groups, with all seven zero-reward samples either
truncated or rejected for a duplicate thinking close. The subsequent prompt check scored
13/16 for native thinking versus 6/16 for explicit thinking instructions.

## Paired prompt check

```bash
git pull --ff-only
sbatch --account=pi_ref4 --partition=gpu --gpus=l40s:1 \
  scripts/solver_pilot_bouchet.sbatch --prompt-check
```

The two arms use the same pinned model, four dev puzzles from preflight, prompt-local
seeds, decoding settings and four completions per puzzle. The candidate uses Qwen's
[native thinking template](https://huggingface.co/Qwen/Qwen3-1.7B) and instructs the
model to submit only the tagged code in its final response. The control retains the
explicit instructions to write thinking tags. Both use the same strict scorer.

The job samples 32 responses total, with zero optimizer updates and no final-test
generation. The output directory is `runs/solver-pilot-JOBID/`. The report counts
strict successes, duplicate closes, cap hits, and mixed groups that include a valid
wrong answer. A diagnostic tests whether removing consecutive duplicate closing tags
would recover an otherwise valid correct answer. It does not alter any reward. Four
paired puzzles are enough to inspect this failure mode but give limited precision.
The default process limit is 105 minutes within the two-hour allocation. Review both
arms before choosing a prompt for training.

## Original one-update preflight

From the repository root, with a clean tracked checkout:

```bash
git pull --ff-only
sbatch --account=pi_ref4 --partition=gpu --gpus=l40s:1 \
  scripts/solver_pilot_bouchet.sbatch --preflight --config configs/solver-pilot-v2.json
```

The original run used one L40S, four CPUs, 64 GB system RAM and a two-hour outer limit.
The commands here explicitly request L40S to reproduce that setup; the current launcher
defaults to H200 for new experiments.
The process uses a 90-minute budget checked between evaluation prompts and optimizer
updates; a single generation/update may cross that boundary. The outer allocation leaves
headroom for setup and such overshoot. This is a bounded diagnostic allocation, not a
prediction that it will take two hours. `unset PYTHONPATH` and the validated expandable
CUDA allocator configuration are retained. A different suitable GPU can be requested
with Slurm flags before the script path; v2 measures a new baseline on that hardware
rather than requiring the historical matrix's L40S reference.

The job freezes/validates inputs, evaluates four fixed development puzzles twice without
updates, performs **one actual GRPO optimizer update** on training puzzles, then evaluates
the same four dev puzzles again. It records finite-loss/gradient checks, actual optimizer
state, adapter tensor changes, reward/advantage consistency, memory, time and separate
training/evaluation token counts. An unchanged adapter produces an incomplete diagnostic,
not a conclusion that the model cannot learn. Inspect whether the sampled training batch
had useful reward variation before diagnosing the cause.

Results default to `runs/solver-pilot-JOBID/`. After completion, return:

```bash
tar -czf solver-pilot-JOBID.tar.gz -C runs solver-pilot-JOBID
```

This contains input snapshots, config/provenance, raw training/evaluation responses,
reports, adapter identity and checkpoint state. No prior GPU output archive is required.
`summary.json` includes a one-update timing extrapolation for forty updates and the
planned evaluation count; it is not a reliable measured full-run estimate.

## Response contract

The shared `SolverProtocol` builds the prompt and scores both training and evaluation.
Native thinking must have one unambiguous, nonempty, closed `<think>...</think>` section.
The subsequent final segment must contain exactly one `<answer>...</answer>` with two
legal integers. Surrounding final explanation is allowed, although the prompt requests
only the tagged final code. Duplicate final tags and orphan/reversed thinking boundaries
are invalid. Tags inside reasoning do not constitute a submitted answer. Boxed-only
answers, unfinished thinking and illegal codes receive zero reward.

The solver reward is **1 for correct-and-valid, otherwise 0**. There is no separate format
bonus. The reports separately record syntax/length/range validity, reasoning closure,
format compliance, final correctness among parseable outputs, primary correct-and-valid
success, EOS and cap hits. A capped output with a fully submitted valid final answer is
not automatically wrong; unfinished reasoning with no final answer is wrong under this
contract. Training retains `mask_truncated_completions=False` explicitly as the plain
baseline. Filtering, loss masking or length penalties require a declared later ablation.

Protocol hashes cover configuration and prompt/parser implementation. Historical v1
matrix reports retain their original scoring. New v2 train/eval reports cannot be used
interchangeably with historical v1 scores as a learning curve. Old entrypoints retain
legacy defaults and do not automatically infer v2 from a dataset filename.

## Frozen data

Preparation enumerates the finite informative-clue paths of length-two, three-symbol,
repeats-allowed Mastermind. There are 537 canonical reachable IDs and 51 symmetry
structures. All 24 existing benchmark IDs in the region plus 16 prior fresh-calibration
IDs are excluded. The remaining pool has 497 IDs and 29 entirely new structures.

| Split | Puzzles | Structures | Examples per legal secret code |
| --- | ---: | ---: | ---: |
| Train | 252 | 39 | 28 |
| Dev | 36 | 6 | 4 |
| Final test | 72 | 6 | 8 |

Allocation uses seed 3042 and hash ordering, never model scores. Dev and test structures
are disjoint from training, each other and the excluded historical structures. Unused
variants of held-out structures are quarantined from training. Training samples its fixed
pool uniformly and may revisit examples; repeated training exposure is logged.

The current allocation contains six single-clue, 78 two-clue and 168 three-clue training
puzzles. Dev has 36 three-clue puzzles; test has 12 two-clue and 60 three-clue puzzles.
This is a structural-generalization check, not a perfectly matched difficulty distribution.
Only six held-out structures per split limit statistical precision. The monitoring subset
contains 18 dev puzzles, two per secret and three per dev structure.

Default data location is `data/solver-pilot-v2/`. Inputs include explicit solver prompts,
legacy canonical task fields, split labels and protocol version. The manifest contains
checksums, secret/clue-pattern coverage, structural quarantine and historical exclusions.
Loading recomputes the allocation and puzzle uniqueness, so editing a manifest checksum
cannot bless a moved held-out task. Differing existing inputs are not overwritten.

CPU-only preparation in an installed project environment:

```bash
python scripts/run_solver_pilot.py --preflight --prepare-only --out runs/solver-pilot-plan
```

The test file is validated and archived for integrity; neither preflight nor training
passes test inputs to generation or scores their outputs.

## Main learning run after preflight

Use the preflight timing/memory results to set a walltime and update budget before
submission. The runner requires an explicit process time limit for main training.
The command structure is:

```bash
sbatch --account=pi_ref4 --partition=gpu --gpus=l40s:1 --time=HH:MM:SS \
  scripts/solver_pilot_bouchet.sbatch --train --config configs/solver-pilot-v2.json \
  --steps 40 --max-seconds SECONDS
```

Replace the time placeholders with measured-budget choices; they are intentionally not
an immediate copy-and-run recommendation. Allow setup/optimizer-boundary headroom between
the process budget and outer allocation. `--steps` permits a declared smaller 1–40 update
pilot if forty updates are unaffordable. `--seed 45` runs a separate replication from the
same pinned base; every invocation requires a fresh output folder. Preflight weights are
not used to initialize the main pilot.

The fixed baseline uses pinned Qwen3-1.7B, LoRA r=16/alpha=32/dropout=0, constant LR 1e-5,
beta 0.04, four completions per training prompt, a sixteen-response generation batch,
four-sequence microbatches, accumulation four and one update iteration. Native-thinking
sampling is temperature 0.6, top-p 0.95, top-k 20, min-p disabled, cap 8,192. These are
the agreed diagnostic settings, not claimed optimal hyperparameters.

Forty updates project to roughly 3.37 million training completion tokens at the earlier
inference lengths. The safety ceiling is derived from the structural maximum:
40 x 16 x 8,192 = 5,242,880 tokens. It is not the old 200k stopping target. The summary
reports optimizer-step completion separately from reaching that safety ceiling; a false
`training_cost.budget_complete` simply means the maximum-token safety bound was not hit.
Actual new training lengths and backward costs must be measured.

One persistent trainer retains optimizer/scheduler/RNG continuity. Checkpoints are saved
at updates 10, 20 and the final/early-stop update, with optimizer, scheduler, RNG, cost and
adapter identity. Checkpoint files alone do not implement automatic interrupted-run resume.

## Evaluation and controls

Evaluation samples two responses per puzzle with a frozen prompt-local seed and batching
convention. It uses the live current adapter, no gradients and the same v2 scorer, with
RNG/model mode restored afterward. Evaluation samples never enter the training token
ledger or advantages. Reports enforce unchanged adapter identity and optimizer progress
during evaluation. An unchanged-checkpoint repeat reports execution variability rather
than imposing an arbitrary accuracy tolerance.

| Point | Evaluation |
| --- | --- |
| Step 0 | Full dev; unchanged-checkpoint repeat on monitor; monitor no-clue control |
| Steps 10, 20 | Monitoring subset |
| Final/early stop | Full dev; monitor no-clue control |

A completed forty-step pilot schedules at most 324 evaluation completions, with at most
2,654,208 completion tokens under the cap. These costs are separate from training costs.
Two outputs per puzzle are a pilot estimate, not high-precision evaluation. Reports show
paired puzzle and structure changes, not independent-completion significance claims.
There is no automatic 50% eligibility gate, winner selection, best-dev checkpoint search,
curriculum update or final-test launch.

When method decisions are frozen, explicit final-test evaluation is available as a
separate job using `--final-test --adapter runs/TRAIN_JOB/adapter --max-seconds SECONDS`
and a fresh output directory. It compares the fresh pinned base and saved adapter on the
same frozen test set after checking protocol, model, dataset and adapter tensor identity.
That command must not be used for repeated protocol selection. Replicate promising or
ambiguous learning results before a strong claim or a curriculum experiment.

## Reading and debugging outputs

- `plan.json`, `experiment_config.json`, `inputs/`: frozen method and input provenance.
- `run_config.json`: effective GPU/software/model/generation/GRPO protocol settings.
- `phase_events.jsonl`: training generation start/completion, so quiet long batches can
  be distinguished from completed optimizer steps.
- `progress.json`, `optimizer_updates.jsonl`, `cost_journal.jsonl`: step progress, adapter
  changes, memory and training costs.
- `eval/*/samples.jsonl`, `eval/*/report.json`, `evaluation_index.json`: raw sampled
  evaluations and separate format/truncation/correctness metrics.
- `unchanged_control.json`: repeated unchanged-checkpoint variability.
- `summary.json`, `report.md`: pilot trajectory, controls, diagnostics, costs and limits.
- `failure.json`, `partial_training_cost.json`: runtime failures and any recorded unused
  generations. Work before a generation can be journaled may consume uncounted GPU time;
  retain Slurm logs/accounting as well.

Finite loss, changed adapters and a rising training reward are mechanics/optimization
evidence. Held-out correct-and-valid gains, considered alongside format gains, no-clue
controls and no-op variability, are the evidence sought for useful solver learning.
