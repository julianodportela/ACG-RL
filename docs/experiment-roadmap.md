# Experiment roadmap after the zero-accuracy baseline

> **Historical plan, retained for provenance.** This was the post-baseline plan after October 17, before the integrated controller and token-budget support existed. Its proposed commands, missing-feature lists and next-run statements describe that stage. Use [current status](status.md), [the current roadmap](roadmap.md) and [the running guide](running.md) for today's project. The later adaptive pilot is recorded in [completed results](joint-uniform-results-30195775.md).

This is the next-run plan following the [October 17 baseline](baseline-2026-10-17.md).
It separates experiments runnable with the current repository from experiments that
need additional implementation. Completed calibration and audit/pilot results are in
[the calibration report](calibration-2026-10-18.md) and
[the sampled-reward report](reward-audit-2026-10-18.md). The latter records the
current decision; this document retains the longer experiment plan.
For the immediate follow-up to the 20-step pilot, use the
[selective-training cluster handoff](next-experiments-cluster-handoff.md).

## What we know and what we need to establish

Qwen3-1.7B scored 0/112 on the four-symbol-position `pilot-v1/hard_dev` puzzles at
both 256 and 2,048 new tokens. At 2,048 tokens, 68/112 outputs reached the limit;
40/112 had valid answer formatting and none of those answers was correct. The oracle
scored 112/112. This shows that extending the budget improved formatting without
demonstrating successful solving. It does not prove that Qwen cannot learn this task.

Before comparing curricula, establish all three of the following:

1. At least some task configurations yield correct model answers.
2. Training produces mixed correct/incorrect rollout groups and measurable solver learning.
3. A fixed development set can detect learning without remaining at zero or saturating.

Hard-dev failure does not establish that training rewards are also zero. Measure both.
Increasing `max_clues` alone is not an easier-task intervention: the current generator
stops at uniqueness, often before reaching that budget. Additional helpful clues would
require a generator change.

## Run order and implementation status

| Stage | Experiment | Current support | Proceed when |
| --- | --- | --- | --- |
| A | Audit saved outputs and verifier alignment | Existing reports and Python API | Scores and prompt semantics are understood |
| B | Shorter-code calibration, smoke then full | Config and commands below | Some configurations succeed without universal truncation |
| C | Small decoding/prompt ablations if needed | Budget and versioned formatting prompt supported; thinking switch remains | A useful evaluation protocol is selected |
| D | Sampled-rollout reward audit and static GRPO pilot | Actual-sampler audit and 20-step GPU pilot completed; see results report | Mixed rewards and reproducible development improvement |
| E | Freeze benchmark and validate learning-value sensitivity | Generator/evaluator supported; controller work remains | Development gain can distinguish useful updates |
| F | Matched four-selector comparison | Adaptive controller and budget accounting need implementation | All methods pass the same integration checks |
| G | Interaction ablations and optional transfer | Additional experiment implementation | Main comparison is complete |

**Current checkpoint:** A/B, the length-matched formatting ablation, and the
conditional 20-step D pilot are complete. Mixed rewards passed the training gate.
Follow the paired-development result and decision in the sampled-reward report
before allocating more solver or curriculum runs. Stages E/F remain unvalidated.

## A. Inspect the existing 2,048-token run

Use the full report under `runs/qwen3-1.7b-baseline-2048-20261017/` on Bouchet.
Keep the original report unchanged. Check its model revision and dataset SHA-256
against the baseline document; use the recorded dataset, not a newly modified grid.

Inspect at least three examples from each available category:

- Format-valid but wrong: compare the proposed code against every clue with
  `feedback(parsed_code, clue.guess)` and inspect which constraints it violates.
- At the token cap without an answer: inspect the beginning and end of the output
  for incomplete reasoning, repeated text, or misunderstanding of the clue rules.
- Finished without a valid answer block: check for an untagged answer, wrong length,
  invalid symbol, or several answer blocks.

Also check any output containing an answer block while reaching the cap; these categories
can overlap. `output_tokens == max_new_tokens` is a cap-hit diagnostic, not an explicit
saved EOS/finish reason. Save a small set of complete examples with IDs, prompts, stored
answers, raw completions, parsed answers, token counts, and constraint violations.

Recompute scores with `reward(task, completion_text)` and format checks with
`parse_answer(completion_text, task.config)`. Confirm that model input contains clues
and rules but never the stored solution. Keep strict scoring as the primary metric;
an exploratory extraction of untagged answers is a separately labeled diagnostic.
Do not silently change parsing to improve reported accuracy.
The current prompt displays a three-symbol example even for other code lengths and
says to adjust it. Check whether wrong-length answers copy that example; a length-matched
example is a specific prompt ablation, not evidence of a verifier failure.

**Decision:** if manual inspection exposes an input, parser, or reward mismatch, fix
and test it before further inference and rerun a small control set. If answers genuinely
violate clues, proceed to easier tasks. Oracle success validates puzzle solvability;
it does not validate the language model's interpretation of the prompt.

## B. Run an easier calibration grid now

The new `configs/calibration-v1.json` uses lengths 2 and 3, alphabets of 3 and 4
symbols, both repetition rules, overlap 0, and a six-clue budget. There are eight puzzles
per configuration per applicable split. One joint configuration is reserved for OOD.
Expected counts: 56 train, 56 development, 56 ID test, and eight OOD test puzzles.

These are exploratory calibration data, not the eventual training benchmark.
`hard_min_length=2` deliberately puts all seven legal training configurations into
the file named `hard_dev`; its name does not mean these puzzles are already known
to be hard. The old `pilot-v1` data and results remain unchanged. Do not evaluate the
new final-test splits during calibration.

From the repository root on the cluster, in a shell where the project is installed:

```bash
acg prepare --config configs/calibration-v1.json --out data/calibration-v1
acg evaluate --data data/calibration-v1/hard_dev.jsonl --backend oracle \
  --output runs/calibration-v1-oracle.json
acg evaluate --data data/calibration-v1/hard_dev.jsonl --backend invalid \
  --output runs/calibration-v1-invalid.json
```

Expect 56/56 and 0/56 respectively. Then create a balanced 14-puzzle smoke subset,
two examples from each configuration. This subset is development-only and has its
own file hash; do not compare it to the full set with `learning-value`.

```bash
python3 - <<'PY'
import json
from collections import Counter
from pathlib import Path

counts = Counter()
source = Path("data/calibration-v1/hard_dev.jsonl")
target = Path("data/calibration-v1/hard_dev-smoke14.jsonl")
with target.open("x") as stream:
    for line in source.read_text().splitlines():
        row = json.loads(line)
        key = json.dumps(row["config"], sort_keys=True)
        if counts[key] < 2:
            stream.write(line + "\n")
            counts[key] += 1
assert len(counts) == 7 and sum(counts.values()) == 14
PY
python3 scripts/evaluate_bouchet.py \
  --data data/calibration-v1/hard_dev-smoke14.jsonl \
  --output runs/calibration-v1-smoke14-2048.json \
  --max-new-tokens 2048 --seed 42 --wait
```

Use the existing reusable allocation; no new worker-count experiment is needed.
If the smoke run produces successes or coherent completed answers worth inspecting,
run the full development set:

```bash
python3 scripts/evaluate_bouchet.py \
  --data data/calibration-v1/hard_dev.jsonl \
  --output runs/calibration-v1-dev-2048.json \
  --max-new-tokens 2048 --seed 42 --wait
```

If the smoke run is entirely wrong and mostly truncated, inspect its outputs and use
C before spending on all 56 examples. Greedy decoding with another seed is not an
independent model trial; use fresh puzzle seeds to confirm apparent success.

For each configuration, report accuracy with uncertainty, format validity, cap-hit
rate, input/output tokens, and realized clue counts. As an exploratory target, seek
configurations spanning roughly 10%–80% accuracy rather than all-zero or all-one
results. This is a screening heuristic, not a statistical acceptance threshold.
Eight examples per configuration are too few to establish precise difficulty.
Confirm promising configurations on 50 or more fresh development puzzles each,
subject to cost and the number of distinct puzzles available.
The smallest spaces can exhaust the generator's distinct outputs: the initial
12-per-split version failed split-disjointness generation locally. The eight-per-split
config was verified. Do not force larger counts by accepting duplicates; for saturated
tiny spaces, report the limitation or enlarge the space and recheck separation.

## C. Diagnose the protocol before escalating compute

Run ablations on the same smoke puzzles, one change at a time. Keep the pinned model
revision, task IDs, and greedy decoding fixed. These comparisons are calibration,
not solver learning, and must never feed `learning-value`.

| Ablation | Size | Question | Implementation |
| --- | --- | --- | --- |
| 2,048 versus 4,096 new tokens | Same 14 puzzles | Does extra budget produce correct finished answers? | Existing `--max-new-tokens` |
| Fixed three-symbol example versus length-matched example | Same 14 puzzles | Is the formatting example causing wrong-length answers? | Implemented as `--prompt-version length-matched-v1`; paired report available |
| Existing prompt versus explicit answer-only wording | Same 14 puzzles | Is unnecessary verbosity preventing answers? | Add a versioned prompt option, metadata, and tests first |
| Thinking disabled versus enabled | Same 14 puzzles at equal cap | Does the chosen reasoning mode help within budget? | Add an explicit evaluator option and metadata first |
| Extra truthful clues after uniqueness | Small matched set from the same secrets | Are sparse clues the main difficulty? | Extend generator and uniqueness/leakage checks first |

For the first row, reuse the smoke command with `--max-new-tokens 4096` and a fresh
output filename. Inspect actual token consumption and GPU time as well as accuracy.
The generic evaluator supports `--prompt-version original` or
`--prompt-version length-matched-v1`; there is no `--thinking` flag.
If 4,096 tokens yields no useful improvement, stop extending the cap and investigate
task/prompt changes. Do not repeatedly double the budget across the whole benchmark.

If even the simplest calibrated tasks remain at zero, test a small set with another
model as a diagnostic, using the generic `acg evaluate --backend hf --model ...`
inside an allocated GPU shell. The Bouchet reusable worker is pinned to Qwen3-1.7B
and cannot select another model. A larger model is an additional compute decision,
not a prerequisite. If the solver changes, restart its baseline calibration.

## D. Establish that solver training has a usable reward signal

**Implemented and run:** the actual training sampler saves per-prompt groups,
completions/token IDs, binary rewards, advantages, sampling settings, prompt IDs, and
token counts. The completion cap is configurable and defaults to 2,048. Greedy
evaluation alone cannot predict the sampled-rollout distribution. A global equal-token
comparison budget remains unimplemented. See the sampled-reward report for outcomes.

Start with 16 prompts spanning promising configurations and four sampled completions
per prompt, matching the starter's `num_generations=4`. Expand to 32 prompts if the
small audit is inconclusive. Record successful rollout fraction, all-wrong groups,
all-correct groups, and mixed groups. Mixed groups provide the relative reward signal
GRPO needs; all-equal binary rewards provide no correctness-driven relative advantage.
Require evidence across several prompts rather than one isolated lucky completion.

If no mixed groups appear, try easier training configurations or the selected protocol
before launching long training. A possible fallback is a small supervised warm start
using train-only verified solutions, followed by a fresh reward audit. That requires
an implementation and protocol change; all curriculum methods must then start from
the same warmed checkpoint and report its additional cost.

Once the audit succeeds, validate the static uniform LoRA/GRPO starter with a
20-step pilot. Run training only inside a GPU allocation. Cluster startup currently
installs model/dev extras; install the training extras in that same environment first:

```bash
# Inside an allocated GPU shell, from the repository root:
source scripts/bouchet_setup.sh
"$ACG_SCRATCH/bootstrap/bin/uv" sync --locked --extra dev --extra model --extra train
python scripts/train_grpo.py --data data/calibration-v1/train.jsonl \
  --model Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --out checkpoints/calibration-uniform-s42 --steps 20 --seed 42 \
  --max-completion-length 2048
```

Do not run this beside a resident evaluation model unless memory has been profiled;
the launcher retains its model allocation. Training needs its own suitable allocation
or an explicitly stopped evaluation session. The pinned training stack completed
the reported H200 pilot; this command starts a new run and requires a fresh output
directory.

Evaluate the base and saved adapter on the same development file with identical
decoding settings, using the generic evaluator inside an allocation. For the adapter,
use `--model checkpoints/calibration-uniform-s42/adapter` and explicitly pass the
same pinned base-model `--revision` argument. The reusable worker cannot load an
adapter. Keep reports separate.
Use `acg learning-value` only after recording actual training-token cost; never
substitute the number of optimizer steps for token count.

**Decision:** inspect rewards, advantage variance, loss, gradients, memory, and
development changes. A 20-step run may show no measurable improvement; treat that
as a small-pilot result. Diagnose reward flow and extend the training block in a
bounded pilot before judging learnability. Repeat a promising pilot with another
training seed before committing to the curriculum comparison.

## E. Freeze the benchmark and validate the selector signal

After calibration, freeze a new versioned grid and fresh puzzle seeds. Include easy
training regions, intermediate regions, and challenging regions with headroom.
Ensure every held-out OOD factor value still occurs in training; reserve combinations,
not an entire unseen factor value. Keep development puzzle IDs disjoint from training
and final tests, and exclude all benchmark IDs from future online generation.

Choose development size from cost and the effect we need to detect; 256–512 puzzles
is an initial planning range, not a powered sample-size calculation. Consider whether
evaluation cost overwhelms training. A gain of one solved puzzle is only `1/N` in
accuracy and is not by itself evidence of a reliable curriculum advantage.

Before adapting selection, run two controls:

1. Reevaluate an unchanged checkpoint with the same greedy protocol. Expect identical
   puzzle scores and zero gain; investigate any differences before attributing them to learning.
2. From the same initial checkpoint, separately train equal-cost blocks on an easier
   and an intermediate configuration. Compare paired development gains, including
   negative changes. Use at least two seeds for this exploratory sensitivity check.

The selector receives post-update minus pre-update development accuracy, not training
accuracy. Retain negative gains. If gains stay zero across useful solver updates,
revise development difficulty, sample size, or feedback-block length before adapting
the selector. Supporting diagnostics such as held-out answer log-likelihood could be
investigated later, but changing the selector objective is a separate documented experiment.

## F. Compare curricula under the same budget

**Implementation prerequisites:** an adaptive GRPO controller; fresh online tasks with
benchmark-ID/OOD exclusions; selector and RNG checkpoint restore; checkpoint identity
tracking; per-block event logs; and measured token-budget enforcement. Selector prototypes
already exist, but none of this orchestration should be assumed implemented.

First run one integration seed for each strategy: uniform, fixed scalar search-space
proxy, independent adaptive values, and joint adaptive values. Start each from the
same solver checkpoint. Use the measured cost of the static pilot to choose a feasible
pilot budget with several feedback blocks. Record and freeze the main budget after
the integration pilot, before inspecting final-test performance.

Use seeds 42, 43, and 44 for the main comparison: four methods times three seeds,
12 runs. Match optimizer settings, rollout sampling, decoding caps, training block
size, feedback frequency, task space, and initial model. Use one selected configuration
per block for clean initial reward attribution; mixed-configuration attribution is
additional work. The scalar prototype is a fixed proxy, not an empirically calibrated
difficulty selector. Describe it accurately in the comparison.

Choose total sampled completion tokens as the primary rollout budget and document
counting boundaries/last-block overshoot before the main runs. Count generated tokens
even when answers are invalid. Also report prompt tokens, optimizer-consumed tokens,
rollout counts, development-evaluation tokens, wall time, GPU type, and total GPU hours.
Evaluate all methods at the same predeclared budget checkpoints. Reuse a previous
post-update development evaluation only if checkpoint, dataset, and protocol match.

Keep `test_id` and `test_ood` unopened for model scoring until predeclared final
checkpoints, after methods and hyperparameters are fixed. Report development learning
curves against tokens/rollouts, final ID/OOD accuracy, cross-seed variation, configuration
probabilities, and feedback overhead. Small seed counts limit certainty. A null result
is valid; do not tune on final tests until the joint selector appears to win.

## G. Test the interaction hypothesis, then consider extensions

If the main pipeline works, prioritize these ablations before adding task families:

- Joint versus independent adaptation under matched compute and exploration settings.
- Joint selector versus a frozen distribution learned during an earlier pilot, to test
  whether online adaptation itself is useful. Use a separate pilot and charge its cost.
- Multiple equal-cost single-configuration updates from a shared checkpoint, measuring
  gains by development slice. Check whether combined factor effects depart from an
  additive explanation, rather than inferring interactions from selection frequency alone.

Only then consider multiple verifiable task families. Measure train-family to
development-family transfer in a matrix, retain negative transfer, and use separate
final tests by family. This is optional scope, not a requirement for the semester result.

## What to bring back after the next cluster session

For A/B, retain and share the small JSON reports and complete selected failures,
not model weights. Record the source commit and whether the tree was dirty.

| Artifact | Required contents |
| --- | --- |
| Dataset manifest | Grid, generation seed, counts, hashes, smoke subset hash |
| Evaluation reports | Raw completions, exact scores, format validity, token counts, pinned model and decoding settings |
| Configuration summary | Correct/total, format-valid/total, cap-hit/total, uncertainty, realized clue counts |
| Failure examples | IDs, prompts, stored answers, completions, parsed codes, violated clues |
| Runtime record | Job ID, GPU, package versions, elapsed time, errors/OOMs |

The immediate audit/pilot decision is recorded in the sampled-reward report.
Reproducible solver learning and a sensitive development signal remain prerequisites
for the main curriculum comparison. Leave the final-test reports absent.
Outputs remain gitignored; put reviewed small summaries in `docs/` and keep the full
reports in an agreed shared location. Follow the course's rules for assessed writing;
this document is an engineering experiment plan.
