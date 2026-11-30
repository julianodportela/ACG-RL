# Project status and evidence

**November 30, 2026.** All 17 main evaluations and the three-way 8B selector comparison are complete. With a fresh training seed, 14B joint scored 565/576 against 557/576 for uniform on fresh held-out puzzles. Outside the training grid it scored 899/960 against 851/960, a gain of 5.00 points [2.71, 7.29]. At 8B, joint finished three answers ahead on fresh puzzles and one ahead outside the grid. Hard practice came closest to the 1.7B parent in both checkpoint experiments. [Team research report](joint-curriculum-research-report.md) · [Final comparisons](../results/v2-transfer-2026-11-28/final/primary/results.md) · [8B selector experiment](../results/v2-transfer-2026-11-28/final/direct/results.md)

**November 29, 2026.** On 144 fresh puzzles the saved adaptive policy gained 1.91
percentage points at 14B and lost 3.30 points at 8B against uniform training. The
prespecified difference between these effects was +5.21 points, with a 95% paired
puzzle-bootstrap interval of +1.91 to +8.85. The four original trained policies
supplied 2,304 fresh responses. Independent-seed training was underway at that point.
[Fresh results and response records](../results/v2-transfer-2026-11-28/README.md)

At the first independent-seed 8B milestone, uniform scored 77/96 on development
responses and adaptive scored 80/96 at 12,288 tokens. The paired difference was
+3.125 percentage points [−4.17, +10.42] across 48 puzzles.
[Development measurement](../results/v2-transfer-2026-11-28/feedback-50m.json)

The seed-11 easy-cell intervention finished 8,032,088 additional training tokens
from its shared 1.7B checkpoint and scored 147/288 on feedback responses at 16,384
tokens. Its matched parent measurement and the remaining intervention arms were
awaiting L40S capacity at 04:00 Eastern on November 29.
[Registered endpoints and job ledger](../results/v2-transfer-2026-11-28/submissions.json)

**November 28, 2026.** On the 42-cell Mastermind grid, the 24 completed seed-0 training
runs yielded 96,768 verified final responses. At a 16,384-token answer budget, joint
logistic selection gained 3.47 percentage points at 14B and lost 5.03 points at 8B
against uniform training at learning rate 5e-5. The running studies test that
size difference on fresh puzzles and a fresh training seed, compare a direct
mixed-group selector, and measure the effect of training on easy, frontier or hard
cells from one common checkpoint. [Historical analysis](../results/v2-completed-2026-11-28/README.md)
· [Prospective studies](../results/v2-transfer-2026-11-28/README.md)

## Earlier controller benchmarks

On November 15, frozen final-test job 33027826 scored the pinned base at 113/144 and
the update-50 adapter at 112/144 on the reserved structural holdout, closing benchmark
v1. Subsequent controller comparisons use a fresh, five-cell benchmark with separate
training, feedback, development and test roles. [Frozen test](solver-final-test-v3.md)
· [Benchmark v2](benchmark-v2.md)

The initial integrated experiment code merged to main at
`3fe73ba11f4c404824e0b90a845e3aca02bbef39`. Initial calibration job 32713133 has
completed and its archived outputs were checked, as were those of focused job 32720828.
The inference matrix completed through native-thinking arm A7 in job 32806933. The
[ordinary-GRPO pilot v2](solver-pilot-v2.md) now has a shared final-answer contract, frozen
structural holdouts and a completed GPU preflight (job 32830003). The update changed
adapter weights, and duplicate thinking tags explained five of seven zero-reward training
responses. The other two reached the token cap.
The paired prompt check subsequently scored 13/16 with native thinking versus 6/16
with explicit thinking instructions. These summary results selected the native prompt.
The v3 ten-update pilot completed as job 32872235 on an H200. Its continuation to fifty
updates completed as job 32960877, validating explicit static-pilot resume.

## Assessment

An operational adaptive joint-configuration selection prototype exists. The committed
experiment records describe GPU validation and a completed uniform/joint pilot. Reliable
solver learning, a matched-cost advantage for ACG, and independent generalization remain
unestablished. The project is at the diagnosis and controlled-replication stage.

## Implemented capabilities

| Capability | Evidence in the repository | Limitation |
| --- | --- | --- |
| Mastermind generator and exact verifier | `tasks.py` and task tests | Uniqueness does not imply model learnability; clue ceiling is not realized clue count |
| Frozen train/dev/ID/OOD splits | `data.py`, configs, manifests in result bundles | Canonical IDs do not eliminate every structural symmetry |
| LoRA/GRPO solver and rollout journal | `training.py`, `train_grpo.py` | Nonzero updates are not proof of useful learning |
| Integrated adaptive loop | `curriculum.py`, `train_curriculum.py` | Development-gain feedback is coarse and adaptively reused |
| Persistent optimizer across blocks | `TrainerContinuity` and one persistent trainer | Saved state does not provide automatic interrupted-run resume |
| Sampled-token target and cost ledger | `budget.py` and optimizer-boundary stopping | Whole-update overshoot can leave arms cost-unmatched |
| Current-checkpoint evaluation | Live-model evaluation in the controller; `evaluate_checkpoint.py` | Older `evaluate_bouchet.py` is a base-only session launcher |
| Uniform/joint orchestration and audits | `run_joint_comparison.py`, `audit_curriculum_run.py` | Newer raw run artifacts are not in the committed bundles |
| Independent/scalar selectors | `selectors.py` | Independent is accepted by the controller; scalar is a fixed proxy outside that entrypoint |
| Ordinary-GRPO pilot v3 | `learning_protocol.py`, `pilot.py`, `pilot_runtime.py`, `run_solver_pilot.py` | Ten-update GPU run verified; stronger and repeated held-out learning evidence remains pending |
| Static v3 checkpoint continuation | `pilot_resume.py`, `run_solver_pilot.py` | Single GPU, completed generation batches and first sampler epoch; adaptive-controller resume remains separate |

Paths in this table are under `src/acg_rl/` or `scripts/`.
The integrated implementation and initial screen have 102 passing CPU tests; the focused
follow-up adds checks for fresh-ID exclusions, per-puzzle repetition, clue-pattern analysis,
structural equivalence, limits and the cluster environment fix. The November 15 suite had
**202 passing tests** in a CPU environment with training dependencies, including matrix
planning, prompt isolation, partial/failure
accounting, thinking-mode execution mocks, cross-stage consistency, the v2 final-answer
contract, frozen structural allocation, live-evaluation/training orchestration and an
actual tiny-model GRPO checkpoint-continuation comparison. The dev-only suite skips
the optional real training test. See [the continuation guide](solver-pilot-extension.md).
CPU and mocked tests do not rerun GPU training.

## Experiment history

| Stage | Recorded outcome | Evidence |
| --- | --- | --- |
| Original baseline, October 17 | Qwen3-1.7B scored 0/112 at both 256 and 2,048 tokens | [Baseline record](baseline-2026-10-17.md) |
| Easier calibration, October 18 | 5/56 correct in that execution setup; chance-level performance not ruled out | [Calibration record](calibration-2026-10-18.md), [raw bundle](../results/calibration-2026-10-18/README.md) |
| Sampled-reward audit, October 18 | 8/16 mixed groups, 12/64 correct completions | [Audit record](reward-audit-2026-10-18.md), [raw bundle](../results/reward-audit-2026-10-18/README.md) |
| Static uniform GRPO pilot, October 18 | Matched development score changed 3/56 to 4/56 after 20 updates | [Pilot record](reward-audit-2026-10-18.md) |
| Adaptive GPU validation, job 30192453 | Two blocks recorded with continuing optimizer state; dev remained 0/14 | [Validation record](joint-gpu-validation-30192453.md) |
| Joint/uniform pilot, job 30195775 | Joint 6/56 versus uniform 4/56, from 5/56 each; inconclusive | [Completed record](joint-uniform-results-30195775.md) |
| Initial calibration, job 32713133 | Selected region: 7/16 screening, 2/16 reserved; mixed groups in 4/8 total prompts | Uploaded run archive independently checked; [follow-up rationale](calibration-focused.md) |
| Focused calibration, job 32720828 | Fresh puzzles: 35/256 with clues, 32/256 without; 28/64 mixed clue-bearing groups | Uploaded archive independently checked; [interpretation and next matrix](model-viability-matrix.md) |
| Viability matrix, completed stage 2 job 32806933 | A7 native thinking: 30/64 with clues versus 8/64 without; matched non-thinking A6: 14/64 with clues | Uploaded archive reviewed; historical whole-response scoring conflated thinking and final tags; inference only, no optimizer updates |

Baseline scores from different hardware/execution setups are not interchangeable. In particular,
the static pilot's 3/56 starting score differs from the later adaptive pilot's 5/56 starting score.
Do not splice these into a single learning curve or treat repeated greedy scores as independent trials.

The static seven-versus-five training-mixture screen has implementation and historical
planning references. This documentation does not infer its final outcome from an old job
reference or treat it as a completed adaptive-curriculum result.

## October adaptive pilot

| Measurement | Uniform | Joint |
| --- | ---: | ---: |
| Starting development score | 5/56 | 5/56 |
| Final development score | 4/56 | 6/56 |
| Actual sampled training completion tokens | 132,142 | 122,223 |
| Optimizer updates | 8 | 7 |
| Completed curriculum blocks | 3 | 3 |
| Development evaluations, including baseline | 4 | 4 |

The recorded joint-minus-uniform difference is **+3.57 percentage points**, with a paired
empirical-bootstrap 95% interval of **[-3.57, +10.71] points**. Actual training costs differ
by **7.51%**, above the predeclared 5% tolerance. This is not a successful equal-cost comparison.

The first two selected configurations were the same in both arms; only the third differed.
First-checkpoint outputs had already diverged before adaptive selection changed the selected
configuration. The record does not isolate that variability. One seed, three blocks and
adaptively reused development scores cannot establish reliable superiority, independent
generalization, or the benefit of joint modeling over independent/scalar methods.
See the completed record for exact protocol, uncertainty calculations and reported runtime.

## Evidence available and still missing

- **Source-verified:** the integrated controller, selector update, checkpoint evaluation,
  optimizer-continuity checks, budget implementation and CPU tests are present in main.
- **Archived raw evidence:** the two October 18 result bundles contain datasets, reports,
  completions, provenance and integrity inventories. Their checksums, static-pilot scores and
  advantages were independently recomputed during the repository review.
- **Newer recorded results:** the adaptive validation and joint/uniform outcomes are committed
  as Markdown records. The raw newer journals, saved evaluation reports, audit outputs and
  model/optimizer binaries are not included in the committed result bundles. This cleanup
  did not retrieve them or repeat those GPU runs.
- **Still to establish:** repeated-seed solver improvement, closely matched realized costs,
  an independent/scalar comparison, and final held-out model evaluation.

A committed narrative is evidence of what was recorded, not a substitute for the raw artifacts.
The records' statements about job completion or released allocations describe those runs;
they are not a live scheduler check.

The user supplied the raw archive for calibration job 32713133 separately. Review verified
all 256 completions, exact scores, grouped advantages, token totals, input partitions and
ranking/confirmation metrics. That archive remains outside Git; its recorded source commit
is `361364f`, with an unidentified dirty-checkout flag. The selected region's pooled 9/32
accuracy is descriptive after selection, not an independent test estimate or a demonstrated
near-50% region. Formatting was valid in 30/32 selected-region completions.

The user also supplied focused job 32720828's archive. All 768 completions were independently
checked against saved scores, group advantages, task partitions and token totals. No scorer
mismatch was found. Fresh clue-bearing accuracy barely exceeded the no-clue control, while
mixed rewards remained present; the run performed no training. Its raw files remain outside
Git. Recorded source was `d4edfe8` with an unidentified dirty-checkout flag, so exact source
equivalence remains uncertain. These are inference results, not evidence of RL learning.

## November 15 controller roadmap

The [frozen final-test comparison](solver-final-test-v3.md) is recorded above; the
[synthesis](experiment-synthesis-2026-11-12.md) lays out the path to the real
joint-versus-uniform run: the [multi-configuration screen](screen-grid-v1.md) to pick
a task space with headroom, a frozen truncation policy, and the `curriculum-v1`
controller port (versioned protocol through dynamic batches, sampled batched
evaluation, and a feedback set disjoint from dev). The [method guide](experiments.md)
defines the intended claims and the controls they require.
