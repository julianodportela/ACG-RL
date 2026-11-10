# Qwen3-1.7B viability test matrix

Prepared November 9, 2026, following focused calibration job 32720828.
**Status: completed through A7 in stage-2 job 32806933.** This page retains the original
matrix design and earlier failure/diagnostic history. Native thinking scored 30/64 with
clues versus 8/64 without; matched non-thinking A6 scored 14/64 with clues. Historical
whole-response parsing conflated thinking and final-answer tags. The current next run is
the [ordinary-GRPO pilot v2](solver-pilot-v2.md), using a repaired shared contract and a
fresh baseline, not another matrix submission.
The allocator diagnostic subsequently reduced reserved memory without changing its
sixteen sampled responses; stage 2 then completed. The earlier diagnostic instructions
below are retained for reproduction, not as the current next submission.
The [runner](../scripts/run_viability_matrix.py) uses the companion
[JSON specification](../configs/viability-matrix-v1.json). Confirmation, RL and stronger-model
comparisons remain separate follow-ups. Budgets below are proposals, not measured runtimes.

## Run on Bouchet

From the repository root, after pulling the commit, submit the first stage:

```bash
git pull --ff-only
sbatch scripts/viability_matrix_bouchet.sbatch --stage 1
```

Supply account/partition flags before the script path if needed. Setup retains
`unset PYTHONPATH`. Outputs go to `runs/viability-JOBID/` and remain git-ignored.
The launcher requests `--gpus=l40s:1` to match the existing L40S reference rather than
accepting whichever GPU type the scheduler allocates. Slurm supports typed GPU requests;
the type name must match the cluster configuration. Inspect `sinfo -p gpu -o "%P %G"`
on the cluster if the request is rejected. This guide does not assert current capacity.
The previous results archive is not required: the runner restores checksummed benchmark
inputs from the committed archive, regenerates seed-2042 fresh puzzles, and verifies
every ID against the specification before loading a model.

CPU-only preparation, inside the installed project environment:

```bash
python scripts/run_viability_matrix.py --stage 1 --prepare-only --out runs/viability-plan
```

Review stage 1 before submitting the longer-budget comparisons. Stage 2 requires its
completed output; replace `STAGE1_JOBID` with the actual job ID:

```bash
sbatch scripts/viability_matrix_bouchet.sbatch --stage 2 --reference runs/viability-STAGE1_JOBID
```

Use the same GPU type and package environment; the runner checks these and initial
adapter hashes across arms and the referenced first stage. A mismatch stops execution.
Always supply `--stage 2 --reference ...` for the second stage: omitting those arguments
runs stage 1 again. A stage-2 submission runs only A5–A7 and reads the completed stage-1
results; it does not regenerate A0–A4. Use a new output directory after a failed job.
Resuming an individual arm in an existing directory is not supported. Keep the failed
directory for provenance and never combine its partial files with a new job's results.
Each arm starts in a new process with the same seed. Its first complete batch profiles
memory; failure stops the stage and retains logs and journals. There is no automatic
retry, resume or batch-size change.

Inspect `report.md`, `summary.json`, and each arm's `process.log`, `run_config.json`,
`rendered_prompts.json`, `memory_profile.json`, `samples.jsonl` and `rollouts.jsonl`.
The parent report updates after each arm; per-arm summaries update after each batch.
The default 12,600-second stage limit includes model startup subprocesses but excludes
environment setup; Slurm provides the outer four-hour limit. Token/time checks retain
complete batches and report overshoot; a timeout or incomplete stage exits nonzero.
Failed generation can consume GPU work before any token journal is available, so saved
token totals are not a substitute for Slurm accounting. Capture results with:

```bash
sacct -j JOBID --format=JobID,State,Elapsed,AllocTRES,MaxRSS
tar -czf viability-JOBID.tar.gz -C runs viability-JOBID
```

For stage 2, return both stage archives: its report includes stage-1 metrics, while
stage-1 raw outputs stay in the original directory. No optimizer or training command
is called by either stage. Final-test inputs are restored solely to preserve dataset
exclusions; they are never passed to model generation or scored here.

## Memory diagnostic after job 32733036

Job 32733036 completed A5, then recorded repeated CUDA allocation warnings during A6.
A6 eventually completed one 16-response batch in about 840 seconds; one response reached
8,192 tokens. Its peaks were 20.2 GB allocated and 47.0 GB reserved. These are separate
maxima, not a simultaneous snapshot, so their gap does not prove fragmentation. No
fatal Python OOM traceback or allocator snapshot was saved. A7 did not start.

At that point the next step was a bounded allocator diagnostic, **not another full-stage submission**:

```bash
sbatch --account=pi_ref4 --partition=gpu scripts/viability_memory_probe_bouchet.sbatch \
  --reference runs/viability-32725929
```

The diagnostic sets `PYTORCH_ALLOC_CONF=backend:native,expandable_segments:True` before
Torch is imported and removes the legacy alias to avoid conflicting inherited settings.
[PyTorch 2.14 documents this experimental allocator option](https://docs.pytorch.org/docs/2.14/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf)
as a way to reduce unusable memory slices when allocation sizes vary. This is a candidate
remedy, not a confirmed root cause or a guarantee that the full stage will fit.

The original model, LoRA initialization, L40S/package checks, prompt, seed, four-sample
groups, 16-response generation batch, dtype, recipe and completion cap are retained.
Only memory management and diagnostic instrumentation change. Existing source/matrix
hash guards remain unchanged: the new diagnostic is a separate script, and the frozen
Python runner and training sources are unmodified. The old reference remains valid.
The first batch includes a known cap-hitting output in the interrupted run, making it
a useful stress case without selecting by correctness or forcing longer completions.

Preparation uses the existing stage-2 preflight. The child then executes A6 with the
original sampler and a one-token **aggregate stop target**, checked after a whole batch.
That target does not cap a response at one token: the 16 completions retain their full
8,192-token allowance. The expected arm summary is therefore `incomplete` with
`sampled_token_limit`; the separate diagnostic result distinguishes successful one-batch
completion from a failure. Validation and unchanged-adapter checks run before success
is reported. No A7, full-stage restart, training or automatic retry follows.

The process timeout is 900 seconds, including model startup; the one-hour allocation
provides separate headroom for environment setup. On timeout the child is terminated,
partial diagnostics are retained and the job exits nonzero. Allocator snapshots record
before/after allocated and reserved memory, inactive split bytes, allocation retries,
OOM counters and available device memory. An interrupted batch may have no token
journal; use Slurm accounting for total consumed time. This cannot locate the exact
failing CUDA operation without a stack or a profiler trace.

Outputs are `runs/viability-memory-JOBID/`, including `memory_probe_config.json`,
`memory_probe_result.json`, `A6/allocator_snapshots.jsonl`, logs, prompts, responses and
ordinary per-arm metadata. Return the diagnostic archive for review:

```bash
tar -czf viability-memory-JOBID.tar.gz -C runs viability-memory-JOBID
```

We will compare saved response IDs/text against the previous first batch and inspect
runtime, warnings and memory counters. Completing one batch does not guarantee later
batches or native thinking will fit. If pressure persists, changing batch size needs
matched controls and an explicit protocol revision; it must not be a silent fallback.

## Question and current evidence

Can this model solve these puzzles under a better generation protocol, and can ordinary
GRPO improve it on unseen puzzles? These are separate questions. Do not infer that the
model cannot learn from an inference-only experiment, or infer general reasoning from
mixed rewards alone.

Job 32720828 gave 35/256 correct fresh-puzzle completions with clues (13.7%), versus
32/256 without clues (12.5%). With clues, 28/64 four-response groups had mixed rewards;
204/256 outputs had valid format and 14/256 hit the completion cap. The saved outputs
showed feedback-interpretation errors as well as formatting problems. These results
justify testing the protocol; they do not establish a useful clue advantage or an
absence of a learning signal. The uploaded archive was independently rescored locally;
its bulk outputs remain ignored under `runs/`, rather than committed here.

Approximately 50% success is a calibration heuristic, **not an RL eligibility gate**.
Group-relative correctness advantages can exist well below 50%. Conversely, 50% overall
accuracy can combine always-right and always-wrong prompts with no within-group signal.
Do not reject an accurate protocol for exceeding 50%; raise difficulty later if needed.

## Frozen comparison

- Use the pinned Qwen3-1.7B revision in the JSON, starting from the same base checkpoint
  with no optimizer updates in the inference screen.
- Reuse all 16 fresh puzzles from job 32720828: length 2, three symbols, repeats allowed,
  at most six clues, overlap 0. Do not select puzzles by their observed success rates.
- Every arm gets four sampled completions per puzzle with clues and four without clues:
  128 completions per arm. Use seed 44, reset between arms. This matches the random-seed
  starting point, not necessarily individual random draws when sequence lengths diverge.
- Keep the same hardware, precision, packages, adapter initialization, batch arrangement,
  scorer, and answer parser across paired comparisons. Record source changes and rendered
  prompts. Preserve saved text, token IDs, finish flags and per-sample exact rewards.
- Keep benchmark final tests out of protocol selection. This small reused cohort is a
  diagnostic screen; confirmation on new puzzles is necessary after selecting a protocol.

## Inference matrix

Recipes are **C**: temperature 1, top-p 1, top-k 0 (current); **N**: temperature 0.7,
top-p 0.8, top-k 20; **H**: temperature 0.6, top-p 0.95, top-k 20. Disable min-p
filtering and retain repetition penalty 1 throughout. N and H follow the publisher's
non-thinking and thinking sampling recommendations, respectively. A recipe comparison
changes several sampling parameters together; it does not isolate temperature alone.

| Arm | Prompt | Native thinking | Recipe | Output cap | Compare with / question |
| --- | --- | --- | --- | ---: | --- |
| A0 | Original | Off | C | 2,048 | Matched baseline; rerun instead of comparing only with the old seed/GPU |
| A1 | Length-matched format | Off | C | 2,048 | A0: does the misleading three-symbol format example matter? |
| A2 | Explicit rules | Off | C | 2,048 | A1: does clearer feedback semantics help? |
| A3 | Rules + worked feedback | Off | C | 2,048 | A2: do concrete examples help? |
| A4 | Rules + worked feedback | Off | N | 2,048 | A3: does the recommended non-thinking recipe help? |
| A5 | Rules + worked feedback | Off | H | 2,048 | A3: control recipe for the thinking comparison |
| A6 | Rules + worked feedback | Off | H | 8,192 | A5: does more output budget help? |
| A7 | Rules + worked feedback | On | H | 8,192 | A6: does native thinking help at matched settings? |

First run A0–A4: 640 completions, at most 1,310,720 generated tokens. Then review and
separately run A5–A7 if warranted: 384 completions, at most 2,359,296 generated tokens.
Propose a separate four-hour allocation for each stage, retaining partial results if
time expires. The first 8,192-token batch profiles memory before continuing through that
arm. Neither stage automatically launches training or a stronger-model comparison.

The long-budget controls are deliberate: comparing A7 directly with A0 would confound
prompt, recipe, thinking and budget. The 8,192 cap is a practical cost limit, not an
exhaustive capability test; heavy truncation makes a negative result inconclusive.

## Exact prompt interventions

Preserve the original task prompt byte-for-byte in A0. For A1, change only its final
format instruction from the existing three-symbol example to:

> Return the code as exactly two integers separated by a space inside one answer tag:
> `<answer>x y</answer>`. Replace x and y with legal symbols.

For A2, retain the same puzzle header, clue order, clue text and A1 output instruction.
Replace the feedback explanation with:

> The secret must satisfy every clue. Exact counts matching symbols in the same
> position. Total matches counts matching symbol occurrences regardless of position:
> for each symbol, use the smaller of its count in the guess and its count in the
> secret, then add across symbols. Misplaced equals total matches minus exact. Count
> each occurrence once. A symbol absent from the guess cannot contribute a match to
> that clue. Exact=0 and misplaced=0 means every symbol in that guess is absent from
> the secret. Repeated symbols are allowed in this puzzle.

For A3–A7, append these fixed examples after that explanation and before the actual
clues, separated by explicit example and actual-puzzle labels:

> Feedback examples only; letters illustrate the rules and are not puzzle answers.
> If the secret were A B and the guess B A, feedback would be exact=0, misplaced=2.
> If the secret were A A and the guess A B, feedback would be exact=1, misplaced=0:
> B is absent, and the guess contains only one A.
> If the secret were C C and the guess A B, feedback would be exact=0, misplaced=0.
> Now solve the actual numeric puzzle below using its clues.

The actual secret never appears in the prompt construction. Letter examples are fixed
before scoring, rather than chosen to match a puzzle's solution. In no-clue controls,
apply the same intervention and examples, remove actual clues, and explicitly ask for
a guess without evidence; do not claim a unique answer can be inferred. Do not feed
tools, solver-generated candidate lists or answer validation back to the model in
this matrix: those would test a different solving setup.

## Measurements and confirmation

Primary: exact sampled accuracy, with paired per-puzzle differences against each
arm's stated control. Also report:

- Clue/no-clue difference and the 1/9 uniform-guess reference; output-code frequencies
  and per-secret results, so a preference for a particular code is visible.
- Mixed four-response groups and nonzero advantages per generated token, separated
  from exact correctness and from the no-clue control's mixed groups.
- Invalid format, cap hits, EOS, completed thinking blocks and output lengths. Thinking
  tokens consume the same completion budget; the answer parser remains unchanged.
- Per-puzzle, feedback-pattern and symmetry-structure slices; generated and prompt
  tokens, elapsed sampling time, allocated GPU time and failed work.

Use puzzle-level paired uncertainty summaries; repeated completions and relabeled
structures are not independent puzzles. Do not give a small screen a numerical
scientific pass/fail gate. A clearer accuracy gain with consistent clue advantage and
usable completion behavior is more convincing than a single near-50% result.

Freeze one selected protocol, then compare it with A0 on 16 new puzzles generated with
seed 4042, excluding all benchmark, replay and screening IDs. Run both conditions and
seeds 45 and 46: 512 completions total. Report structural overlap separately; never
duplicate puzzles to fill a quota. If this tiny task space cannot provide enough new
inputs, report that limitation before changing the task space. Confirmation counts
and cost are separate from the two screening stages.

## Bounded ordinary-GRPO learning test

Even if inference gains are disappointing, one controlled learning probe is reasonable
because mixed rewards already exist. Use ordinary static/uniform GRPO in this focused
region, before ACG. Freeze the selected prompt/mode/recipe, start again from the pinned
base model, and retain the existing LoRA/GRPO setup except for these proposed probe
limits: constant learning rate 1e-5, target 200,000 actual sampled completion tokens,
maximum 40 optimizer updates, seed 44. Record checkpoint evaluations around 50k, 100k
and 200k tokens at update boundaries, including actual overshoot and the reason for
stopping. Reaching 40 updates first is a smaller-budget result, not a 200k-token run.

Prepare fresh training inputs excluding all calibration and frozen development IDs;
balance secret frequencies where the finite generator supports it. Verify feasible
data support on CPU before scheduling a GPU job, and never silently duplicate inputs
to satisfy quotas. Freeze a separate development set before training, report symmetry
overlap, and evaluate the unchanged base and trained checkpoints under identical
settings. Report sampled accuracy as primary; greedy accuracy is a separately labeled
diagnostic. Include clue/no-clue controls and output-code frequencies on development.
If using thinking mode, first verify that training and evaluation render that same mode
and that prompts are not truncated. Preserve the existing exact reward definition.

Inspect finite losses, nonzero advantages, optimizer steps and actual adapter changes.
A flat score with no effective updates is an implementation diagnosis. Training reward
improving without development/clue-control gains is insufficient evidence of useful
reasoning improvement. A promising or ambiguous result needs a second training seed;
one short null result does not prove the model cannot learn. These are proposed probe
settings, not established optimal hyperparameters or a full hyperparameter search.

## Decisions supported by these tests

| Observation | Next action |
| --- | --- |
| Protocol change improves accuracy and its clue advantage confirms | Freeze it; test ordinary GRPO before adaptive selection |
| Inference stays weak, but GRPO improves held-out clue-based solving | Keep the model and establish reproducibility; 50% initial accuracy was unnecessary |
| Training improves only seen puzzles or favored output codes | Diagnose generalization/data balance; do not claim curriculum success |
| Inference and the verified bounded learning probe remain unproductive | Compare a stronger reference before spending on ACG |
| Stronger reference succeeds under the matched protocol | Switching is a practical choice; parameter count is not the only changed property |
| Both models struggle, or outputs still mostly truncate | Revisit protocol, tasks and compute; model weakness alone is not established |

For the conditional reference, Qwen3-4B is a candidate, not an automatic job. Pin its
revision and profile memory before execution. Use the same puzzles, selected prompt,
mode, recipe and cap as the 1.7B reference. Report tokenizer and runtime differences.
No larger curriculum experiment is justified until a useful solver-learning comparison
is available. Supervised warm starts or tool-assisted solving would be separate method
changes requiring their own discussion, not hidden additions to this matrix.

## Sources

- [Slurm sbatch GPU requests](https://slurm.schedmd.com/sbatch.html#OPT_gpus):
  GPU type/count syntax; available type names depend on the cluster configuration.
- [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B#best-practices):
  native thinking switch and recommended sampling recipes.
- [Pinned TRL group-relative advantage calculation](https://github.com/huggingface/trl/blob/v0.18.2/trl/trainer/grpo_trainer.py#L1093-L1104):
  why mixed rewards matter without requiring 50% accuracy.
