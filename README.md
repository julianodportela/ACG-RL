# ACG-RL

**Learning What to Learn: Adaptive Curriculum Generation for LLM Reinforcement Learning**

Juliano Dantas Portela, Yagiz Devre, Can Erol, and Eric Yoon.

On November 28, the 42-cell Mastermind study verified 24 completed training runs.
At a 16,384-token answer budget and learning rate 5e-5, adaptive training raised
held-out accuracy at 14B and lowered it at 8B on seed 0. Fresh-puzzle evaluations,
an independent training seed and randomized checkpoint interventions test how this
result transfers. The follow-up 8B experiment directly predicts which puzzle groups
will supply both successful and unsuccessful answers.
[Historical results and figure](results/v2-completed-2026-11-28/README.md) ·
[Production study](results/v2-transfer-2026-11-28/README.md)

## The project

We study whether selecting **joint combinations of problem properties** makes language-model
reinforcement learning more effective under a fixed training budget. Uniform sampling can spend
compute on problems that are already mastered or too difficult to provide useful feedback.
Our hypothesis is that training value depends on interactions between properties, so choosing
each property independently may miss useful combinations.

Mastermind is the initial controlled environment: infer a unique secret code from guesses and
their exact-position and misplaced-symbol counts. A deterministic generator produces puzzles,
and an exact verifier scores the solver's answers. The generator exposes code length, alphabet
size, repetition, maximum clue count, and guess overlap. The completed adaptive pilot varied
the first three; maximum clues and overlap were fixed.

The solver is **Qwen3-1.7B with LoRA and GRPO**. The adaptive curriculum generation (ACG)
controller selects a configuration, trains the solver for a block, measures development-accuracy
change, and updates the joint sampling distribution. Solver rewards are binary answer
correctness; selector feedback is subsequent development improvement. The primary comparison
is **joint ACG + GRPO versus uniform configuration selection + GRPO**.

## November controller pilot

Status reviewed **November 10, 2026**. The integrated experiment implementation was merged
to main at `3fe73ba`, after development on `experiment/joint-vs-uniform`. The first calibration
screen, focused follow-up, inference matrix and one-update GRPO preflight have completed.
The completed prompt check favored native thinking, with 13/16 correct responses versus
6/16 under explicit thinking instructions. The ten-update ordinary-GRPO run completed.
The fifty-update continuation also completed. Its subsequent frozen comparison scored
113/144 for the base and 112/144 for the update-50 adapter.

- Implemented: generator/verifier, frozen splits, LoRA/GRPO, persistent adaptive training,
  checkpoint evaluation, selector feedback, token accounting, and comparison/audit scripts.
- Recorded experiments: baseline calibration, a sampled-reward audit, a static GRPO pilot,
  adaptive GPU validation, and a one-seed joint-versus-uniform pilot.
- Unresolved: reliable solver learning, execution variability, closely matched realized costs,
  multiple training seeds, and independent evidence that joint selection improves generalization.
- Automatic recovery of an interrupted adaptive run is not implemented.

The October adaptive pilot recorded the following results.

| Measurement | Uniform GRPO | Joint ACG + GRPO |
| --- | ---: | ---: |
| Initial development answers correct | 5/56 | 5/56 |
| Final development answers correct | 4/56 | 6/56 |
| Sampled training completion tokens | 132,142 | 122,223 |

**This is an inconclusive operational pilot.** The joint-minus-uniform difference is
+3.57 percentage points, with a reported paired 95% interval of [-3.57, +10.71] points.
Costs differed by 7.51%, exceeding the planned 5% tolerance. There were only three training
blocks, and development data were reused as selector feedback. These results do not establish
an equal-cost advantage or independent held-out generalization.

See [project status and evidence](docs/status.md) for verification limits and experiment history,
and the [completed pilot record](docs/joint-uniform-results-30195775.md) for details.

The subsequent calibration (job 32713133) found 43.75% screening accuracy in the length-2,
three-symbol, repeats-allowed region, but only 12.5% on reserved puzzles. Mixed rewards
exist, yet stable near-50% performance has not been established. The focused follow-up
(job 32720828) scored 35/256 with clues versus 32/256 without on fresh puzzles, with mixed
rewards in 28/64 clue-bearing groups. The
[model viability matrix](docs/model-viability-matrix.md) then completed: native thinking
scored 30/64 versus 14/64 for its non-thinking control, with 22/48 versus 7/48 on multi-clue
puzzles. Whole-response parsing confounded final-answer and thinking tags, and truncation
remained common. The [ordinary-GRPO pilot v2](docs/solver-pilot-v2.md) fixes that contract,
freezes balanced structural holdouts and first validates one actual optimizer update.

## Start here

| Document | Purpose |
| --- | --- |
| [Project status](docs/status.md) | What exists, what has been recorded, and what remains unproven |
| [Method and experiment design](docs/experiments.md) | Selector, solver, data splits, baselines, and comparison rules |
| [Roadmap](docs/roadmap.md) | Immediate diagnostics and later research milestones |
| [Ordinary GRPO learning pilot v3](docs/solver-pilot-v3.md) | Completed ten-update protocol and final-answer scoring |
| [Solver pilot continuation](docs/solver-pilot-extension.md) | Resume update 10 and train to update 50 on H200/H100 |
| [Frozen final-test comparison](docs/solver-final-test-v3.md) | Current base-versus-update-50 evaluation on the reserved test set |
| [Ordinary GRPO pilot v2](docs/solver-pilot-v2.md) | Completed preflight and paired prompt check |
| [Model viability matrix](docs/model-viability-matrix.md) | Completed inference comparisons and their original design |
| [Focused calibration](docs/calibration-focused.md) | Protocol used by completed job 32720828 |
| [Initial calibration](docs/calibration.md) | Original seven-configuration screen and interpretation |
| [Running the project](docs/running.md) | Local setup, CPU checks, datasets, and GPU entrypoints |
| [Documentation index](docs/README.md) | Current guides and historical experiment records |
| [Contributing](CONTRIBUTING.md) | Development workflow and evidence standards |

## Quick start: CPU checks

Python 3.11+ and uv are used by the locked development workflow.
From a Git checkout of the repository:

```bash
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q

uv run --no-sync acg prepare --config configs/calibration-v1.json --out data/calibration-v1
uv run --no-sync acg evaluate --data data/calibration-v1/hard_dev.jsonl \
  --backend oracle --output runs/calibration-oracle.json
uv run --no-sync acg evaluate --data data/calibration-v1/hard_dev.jsonl \
  --backend invalid --output runs/calibration-invalid.json
```

Use fresh output paths: dataset/report commands refuse to overwrite artifacts. Oracle and
invalid controls should score 100% and 0%; neither measures language-model performance.
These checks need no model downloads. GPU setup and training are separate steps in
[the running guide](docs/running.md).

## Research aims

The research aim is to establish whether joint adaptive selection improves learning efficiency
over uniform sampling at equal training cost. First establish a useful task/generation protocol
and demonstrate that ordinary GRPO improves held-out solving. Roughly 50% sampled correctness
is a calibration heuristic, not a prerequisite for a bounded learning test; inspect actual
within-prompt mixed rewards and clue-control gains. From that working region, validate block
feedback and build up difficulty before a stronger adaptive comparison with repeated seeds
and independent evaluation. See [the roadmap](docs/roadmap.md) for the calibration-first sequence.

A specific claim about interactions needs independent-attribute and scalar controls as well
as uniform sampling. Transfer to other task families or selection from an existing dataset
is a later extension, conditional on useful Mastermind results. See [the roadmap](docs/roadmap.md).

## Implementation map

| Path | Responsibility |
| --- | --- |
| `src/acg_rl/tasks.py`, `data.py` | Puzzles, exact scoring, disjoint datasets and manifests |
| `src/acg_rl/selectors.py` | Uniform, scalar-proxy, independent and joint selector prototypes |
| `src/acg_rl/curriculum.py` | Block controller, task sources, checkpoint and optimizer continuity |
| `src/acg_rl/training.py`, `budget.py` | GRPO integration and sampled/consumed token accounting |
| `src/acg_rl/evaluation.py`, `comparison.py` | Inference, paired gains and comparison checks |
| `scripts/train_curriculum.py` | Persistent adaptive solver training |
| `scripts/run_joint_comparison.py` | Validation and uniform/joint pilot orchestration |
| `scripts/evaluate_checkpoint.py` | Explicit adapter evaluation and execution controls |
| `tests/` | CPU and mocked integration checks; these do not execute GPU training |

Bulk datasets, weights, environments, and run outputs are ignored by Git. The two committed
October 18 result bundles include shareable raw artifacts; the newer joint comparison currently
has committed summaries without its raw run bundle. Keep that evidence distinction explicit.
