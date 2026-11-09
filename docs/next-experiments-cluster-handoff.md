# Cluster handoff: test whether selective training improves held-out learning

> **Historical handoff for a static full-space versus active-five screen.** This is a different experiment from joint-versus-uniform adaptive selection. Its missing-feature lists, dates, run matrix and budget describe the handoff when written; they are not current implementation status or a standing execution plan. See [current status](status.md), [roadmap](roadmap.md) and [running](running.md).

This handoff starts from the [sampled-reward audit and GRPO pilot](reward-audit-2026-10-18.md)
archived in commit `37dd4cf`. It updates the immediate priorities in the
[longer roadmap](experiment-roadmap.md). Implement and validate the small missing
controls below, then run the bounded experiment sequence. Do not launch the full
four-selector study, a large hyperparameter search, or final-test evaluation.

## Research question and current evidence

**Question:** under the same rollout-token budget, does uniform training over a
subset with more mixed-reward groups improve development performance more than
uniform training over the full task space?

What the completed experiments establish:

- The sampler can produce correctness-driven relative advantages: 8/16 audit groups
  were mixed, with 12/64 correct completions. This is a trainability prerequisite,
  not proof that training generalizes or that reasoning exceeds chance.
- The 20-step uniform pilot updated parameters, but development accuracy changed
  only from 3/56 to 4/56. Four puzzles improved and three regressed; the paired
  bootstrap interval for gain was -7.14 to +10.71 percentage points.
- Completion behavior worsened: valid answers fell from 38/56 to 31/56, cap hits
  rose from 17/56 to 22/56, and output tokens rose from 72,157 to 81,081.
- The length-matched formatting example changed 1/14 correct to 3/14 in a separate
  comparison. It warrants replication, not adoption as a proven improvement.
- Historical scores from other GPUs are not interchangeable baselines. The
  pilot's matched starting score is 3/56, not the earlier calibration's 5/56.

The two configurations proposed for exclusion used 130,615/363,606 training
completion tokens (35.9%) and supplied 3/29 mixed groups (10.3%). These are
observational pilot diagnostics. Low mixed-reward frequency does not prove low
learning value; the following experiment tests that assumption through held-out gains.

## Fixed scope and run order

1. Validate artifacts, budget accounting, and unchanged-checkpoint controls.
2. Run two training arms with training seeds 43 and 44: four fresh runs total.
3. Replicate the prompt-format comparison on the full development set separately.
4. Return the artifacts and interpretation. Apply the decision table below before
   any extension.

Use a planning ceiling of **six allocated single-GPU hours for this round**, counting
failed/cancelled jobs. Estimate feasibility from the allocated hardware before
launching the four runs. If the ceiling or a job's wall time is insufficient, return
partial results with missing runs explicitly marked; do not silently increase scope.
The H200 pilot's roughly 20-minute training and 44-minute paired evaluation timings
are planning observations, not guarantees for other GPUs. Release allocations when
their planned work finishes. Reuse a suitable allocation/model where practical, but
do not keep competing resident evaluation and training models on an unprofiled GPU.

## Frozen protocol

| Item | Setting |
| --- | --- |
| Initial model | Fresh Qwen3-1.7B base for every run; never continue the pilot adapter |
| Model revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Training data | Existing `data/calibration-v1/train.jsonl`; no new online generation this round |
| Development data | Existing 56-puzzle `data/calibration-v1/hard_dev.jsonl` |
| Training prompt | `original` in both arms |
| Thinking | Disabled |
| Sampler | Four completions per prompt; temperature 1.0, top-p 1.0, top-k/min-p disabled, repetition penalty 1.0 |
| Completion cap | 2,048 for training and evaluation |
| Evaluation | Greedy, seed 42, original prompt, matching GPU type/dtype/attention backend and worker count within each paired comparison |
| Backend | cuDNN SDPA disabled consistently, as in the accepted pilot |
| LoRA | Rank 16, alpha 32, dropout 0, same target modules as the accepted pilot |
| GRPO | Beta 0.04; microbatch 4; accumulation 4; generation batch 16; dropout disabled |
| Optimizer | Retain the accepted optimizer/settings; learning rate 1e-5 |
| Learning-rate schedule | Constant, no warmup, for both new arms; record this explicit change from the historical 20-step decay schedule |
| Training seeds | 43 and 44; seed controls initialization/sampling/data order, not independent greedy evaluations |
| Primary cost target | 400,000 actual sampled completion tokens per run, including invalid, wrong, and capped rollouts |
| Maximum optimizer steps | 40 per run; hitting this limit before the token target makes the run incomplete for the budget comparison |
| Checkpoints | Save final adapter and resume state; use existing metadata and rollout journaling |

Constant learning rate removes a step-count-dependent decay confound when one arm
can afford more optimizer updates within the token budget. This makes the new runs
a new controlled protocol, not exact replications to pool with the historical pilot.
Do not additionally change beta, generation count, reward function, loss type, prompt,
or truncation handling in this round.

Verify train SHA-256 `7880ce74988cbc49ba7bbda86d0973cd5a77a4a029730b33638be1eeac773878`
and development SHA-256 `88031b20fff72f86a5ef7958cbf2761c039c4ba8fac8f20d5b1c97d2cf3d79d3`.
The published archive contains both inputs. Restore to a fresh directory or verify
existing files; do not overwrite local results. Commit implementation changes before
accepted runs and record the source revision and clean/dirty status.

## Implementation prerequisites: do these before GPU comparisons

The current training script supports completion budgets per response and rollout
accounting, but **does not enforce a global token-budget stop or expose the new
schedule**. Do not invent CLI flags in a submission script and assume they exist.

Add and test:

1. A global sampled-completion-token target and a constant learning-rate schedule
   option. Count cost from generated completion IDs/EOS masks, including discarded
   or unused generated samples. Keep optimizer-consumed tokens separately. Stop at
   the next safe optimizer boundary once the target is reached; retain four-sample
   prompt groups and do not alter sampling settings/caps to fill a residual budget.
2. A fixed training subset for arm B, preserving `split="train"`, task IDs, prompts,
   and stored answers. Save its source hash, own hash, and inclusion/exclusion keys.
3. A per-step cumulative cost journal and final stop reason. Record actual budget
   overshoot, unused rollout cost, optimizer updates, and effective generation settings.
4. Paired evaluation orchestration that records checkpoint identity, dataset hash,
   prompt, GPU, dtype, attention settings, worker count, and package versions. Verify
   pinned base revision when loading each adapter, as the accepted evaluator does.

Use synthetic token records to test budget stopping, invalid/capped-sample accounting,
group boundaries, and overshoot without a model download. Run existing CPU checks.
Then perform a small GPU smoke check of the new stop/schedule before full runs.

Budget granularity matters: a whole generation batch can contain up to 32,768
completion tokens. Aim for actual arm costs within 5% for each seed and report them
explicitly. If they differ more, label the comparison budget-mismatched; preserve
artifacts and report checkpoint-aligned sensitivity where available. Do not call
unequal runs exactly matched, hide overshoot, or rerun selectively based on accuracy.

## Experiment 0: establish execution and evaluation consistency

Within the execution setup planned for the main runs:

- Evaluate the unchanged base twice on the same frozen smoke-14 development inputs,
  with the same decoding seed, workers, backend, and device. Compare complete output
  texts and strict scores by ID. Expect exact equality and zero accuracy gain.
- Check the adapter loading path: an adapter-disabled/no-op path should agree with
  the base under the same effective protocol. Do not describe a trained adapter as
  a no-update control. This may require an explicit PEFT disable-adapter context.
- If either control disagrees, reproduce serially and inspect dtype, backend,
  tokenizer, loaded revision, and concurrency. Do not proceed to attributing small
  development gains to learning until the mismatch is understood and the protocol
  is frozen. Compare only runs made with that frozen protocol afterward.

The smoke control is a screen. For each accepted training run obtain a full 56-puzzle
base evaluation and a full post-training evaluation on matching execution settings.
Reuse an existing base report only when the actual checkpoint and complete protocol
match; historical scores on different hardware do not qualify.

## Experiment 1: full-space versus learnable-region training

| Arm | Distribution | Number of training puzzles |
| --- | --- | --- |
| A: `uniform-all` | Uniform over all seven existing configurations | 56 |
| B: `uniform-active5` | Uniform over the five remaining configurations after the exclusions below | 40 |

Exclude exactly `(length=3, symbols=4, repeats=False)` and
`(length=3, symbols=3, repeats=True)` from arm B. Both have clue budget six and
overlap zero. The other task fields remain unchanged. Since every retained
configuration has eight puzzles, uniform puzzle sampling also weights the retained
configurations equally. Freeze this rule before observing new outcomes.

Run matrix:

| Run ID | Arm | Training seed | Starting checkpoint | Target completion tokens |
| --- | --- | --- | --- | --- |
| `all-s43` | A | 43 | Pinned base | 400,000 |
| `active5-s43` | B | 43 | Pinned base | 400,000 |
| `all-s44` | A | 44 | Pinned base | 400,000 |
| `active5-s44` | B | 44 | Pinned base | 400,000 |

Alternate/order-balance arms: A then B for seed 43, B then A for seed 44, subject to
scheduler availability. Keep paired arms on the same GPU type and software protocol.
If hardware must differ, report the limitation; do not pool it away. All runs start
fresh with independent optimizers. Each pair uses the same seed, but different task
distributions necessarily change sampling trajectories.

Score **all seven development configurations** for both arms, including excluded
regions. The primary outcome is full-development accuracy gain per run and the
within-seed difference `gain(B) - gain(A)`. Also report gains over the retained five
and excluded two configurations separately. A subset improvement alone is not
evidence of positive transfer to the excluded configurations.

Report mixed groups per 100,000 sampled completion tokens, strict training reward,
nonzero advantages, completion length, cap rate, invalid-output rate, gradient/loss
statistics, and update count. More mixed groups explain a possible mechanism but
are not a substitute for development improvement. Arm B also repeats a smaller
finite training set more often; this experiment cannot isolate that effect from
configuration selection. Record exposures per task and treat fresh-puzzle replication
as necessary before broader claims.

Compare actual token costs and report prompt tokens and wall time separately. A
completion-token budget is not exact total FLOP matching. Do not claim the result
is the proposed learned joint curriculum: both arms are static baselines.

## Experiment 2: confirm the formatting intervention separately

On the same 56 development puzzles and one fixed execution setup, use the existing
base model to compare `original` and `length-matched-v1` at 2,048 tokens. The current
`scripts/prompt_ablation.py` supports this comparison. Use a fresh output path:

```bash
# Inside an allocated GPU shell with the locked model/training environment active:
python scripts/prompt_ablation.py \
  --data data/calibration-v1/hard_dev.jsonl \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --max-new-tokens 2048 --seed 42 --workers 4 \
  --out runs/solver-direction-v2/prompt-full56
```

Report paired accuracy changes, wrong-length blocks, format validity, cap hits, and
output cost. Unchanged length-three prompts are a consistency control. Check whether
correct answers copy the displayed example; the example must never read the stored
solution. Do not count the earlier smoke subset and its full-set repetition as
independent data. Do not switch arm A or B to the revised prompt mid-experiment.

If formatting improves convincingly, select and freeze the revised prompt for a
future training round, rerunning a matched baseline/audit as needed. A prompt change
is not a solver update and must not be passed to `learning-value`.

## Interpretation and next research direction

| Outcome | Interpretation | Next bounded step |
| --- | --- | --- |
| B improves full development more than A in both seeds, with acceptable completion behavior | Preliminary support for selective compute allocation; two seeds are still weak evidence | Replicate on fresh disjoint puzzles and another seed; then compare a simple adaptive learnability baseline with uniform |
| B improves only retained configurations | Specialization, not demonstrated transfer | Test per-configuration equal-cost blocks from the same checkpoint and measure the transfer matrix |
| Both arms improve similarly | Solver learning may work; subset selection has no demonstrated advantage | Confirm learning on fresh development data, then test whether adaptation adds value |
| Training reward rises but development remains flat | Possible memorization/answer-prior fitting, insensitive development data, or insufficient updates | Inspect exposures/failures, then test fresh held-out puzzles and development-signal sensitivity |
| Both arms stay flat or degrade formatting | No reliable solver-learning result under this protocol | Diagnose length/truncation and bounded training duration before considering a train-only supervised warm start |
| Controls fail or effective settings drift | Execution confound | Fix and rerun controls; label affected comparisons invalid |

For each run compute paired gains and intervals; compare arms on common puzzle IDs.
With only two training seeds, show both seed-specific differences. A puzzle bootstrap
does not estimate uncertainty over training seeds, and overlapping intervals are
not a formal test of equal arm performance. Directional consistency is a screening
criterion, not a statistical proof. Keep negative gains and conflicting outcomes.

Potential follow-up: a label-permutation robustness check. Consistently rename symbols
in clues and the verifier target while preserving puzzle structure, and test whether
scores survive relabeling. Validate uniqueness and exclude overlapping benchmark IDs.
Treat relabeled versions as correlated presentations of the same puzzle, not independent
samples. This can distinguish fragile answer-example preferences from more general
constraint use, but it is outside this round's GPU budget.

Do not force large sample counts in saturated tiny task spaces. Fresh development
generation must exclude all existing train/development/final-test IDs and verify
uniqueness. If that leaves too few puzzles, report the limitation and propose a
larger task space; never manufacture confidence with duplicate puzzles.

## Stop conditions and artifacts to return

Stop the affected run on non-finite loss/gradients, sampler/protocol mismatch, missing
checkpoint provenance, invalid group accounting, or recurrent OOM. Preserve failed
attempts and their cost. Do not silently change caps, batches, or backends for one arm.
If a correction is necessary, version the protocol and apply it to all affected arms.
If most groups become all-wrong, retain the result rather than replacing hard prompts
within a run. Report that the signal deteriorated.

Return a concise summary plus a checksummed shareable archive containing:

- Frozen protocol, code commit, package/runtime versions, job IDs, GPU-hour accounting,
  ordered run manifest, and deviations or missing runs.
- Dataset/subset hashes and exact task IDs; evaluation checkpoint identities and settings.
- Unchanged/no-op control outputs and comparisons.
- Every sampled completion, token IDs, reward, format check, advantage, group ID,
  configuration, training step, cumulative sampled/optimizer token counts, and stop reason.
- Base/post-training development reports; strict accuracy, intervals, per-configuration
  changes, retained/excluded slices, format/cap diagnostics, and complete failure examples.
- Training logs, parameter/checkpoint integrity checks, adapter locations and hashes,
  and independent recomputation of scores and token accounting.
- Full prompt-ablation reports and the paired comparison.

Keep model/optimizer binaries and environments out of Git. Preserve them on the
cluster for resume, with integrity metadata in the archive. As in previous rounds,
commit a reviewed summary and manageable results archive under `docs/` and `results/`.
Keep **final-test model scoring absent**. End the round with one explicit conclusion:
selective training is promising, inconclusive, or not supported, and what the evidence
actually permits. Do not automatically start another experiment round.
