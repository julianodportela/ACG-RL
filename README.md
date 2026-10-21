# ACG-RL

**Learning What to Learn: Adaptive Curriculum Generation for LLM RL.**
Semester research project by Juliano Dantas Portela, Yagiz Devre, Can Erol, and Eric Yoon.

We study whether choosing **joint combinations of task properties** improves learning
under a fixed compute budget. The initial environment is uniquely solvable Mastermind,
with an exact verifier and Qwen3-1.7B as the proposed solver.

After the zero-accuracy baseline, follow the [experiment roadmap](docs/experiment-roadmap.md).
It gives the next cluster runs, an easier calibration grid, decision points, and the
implementation requirements before training and curriculum comparisons.
The [sampled-reward audit and 20-step pilot](docs/reward-audit-2026-10-18.md)
record the next completed gates; the [audit protocol](docs/reward-audit-protocol.md)
defines the sampler, completion budget, and conditional training decision.
The current next-run instructions are in the
[cluster handoff for selective-training experiments](docs/next-experiments-cluster-handoff.md).
It specifies the controls, two-arm comparison, implementation prerequisites, fixed
settings, stopping rules, and artifacts for the experimentation agent.

## Start developing

Python 3.11+; the generator, evaluator controls, and selectors need no model downloads.
Run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
pytest -q

acg prepare --config configs/default.json --out data/pilot-v1
acg evaluate --data data/pilot-v1/hard_dev.jsonl --backend oracle --output runs/oracle.json
acg evaluate --data data/pilot-v1/hard_dev.jsonl --backend invalid --output runs/invalid.json
```

The oracle solves constraints independently; it should score 100%. The deliberately
invalid control should score 0%. Neither measures language-model performance.
Dataset and report commands refuse to overwrite existing artifacts.

## First experiment: measure the untrained solver

The TA's first question is a prerequisite: are these puzzles hard enough for the base
model? On a GPU machine (or a slow CPU for a tiny pilot):

```bash
python -m pip install -e '.[model]'
acg evaluate --data data/pilot-v1/hard_dev.jsonl --backend hf \
  --model Qwen/Qwen3-1.7B --revision MODEL_COMMIT_HASH \
  --max-new-tokens 2048 \
  --output runs/qwen-base-hard-dev.json
```

Replace `MODEL_COMMIT_HASH` with the model's actual Hugging Face commit. Omit
`--revision` for initial exploration; the resolved commit is recorded when available.
Model downloads need Hugging Face network access. The Bouchet startup described below
restores the pinned snapshot automatically. Alternatively, use `--model /path/to/local/model`.

Read `by_config`, the 95% accuracy interval, and format validity before drawing
conclusions. The default is a **small plumbing pilot**, with only eight examples per
configuration. Increase `samples_per_config` for calibration. If the model saturates,
increase code length/alphabet size or reduce clue budgets and regenerate a new version.
Change one factor at a time and inspect generation failure rates. Exact enumeration
currently caps the space at 20,000 codes.

On Yale Bouchet, submit from the repository root with
`python3 scripts/evaluate_bouchet.py --output runs/qwen-base-hard-dev-2048.json`.
This queues the evaluation in the existing GPU session, or submits one if its
allocation has ended. The worker retains its allocation and loaded model between
runs until the requested Slurm wall time expires; completing a run does not cancel
the job. Concurrent submissions share one allocation. They run sequentially by
default; use `--workers N` (one to four) after measuring throughput on the allocated
GPU. This updates the active session without replacing its job. Workers share the
resident model with independent decoding settings; only greedy inference is supported.
Concurrency is capped at the allocation's CPU count. Request
status files record completion or errors, and reports refuse to overwrite existing
files. Add `--wait` to wait for the report; it tolerates brief cross-node filesystem
publication delays without rerunning inference. Slurm's wall-time limit still applies;
unfinished evaluations are not automatically replayed.
The Bouchet launcher defaults to **2,048 new tokens**, greedy decoding, and
thinking disabled. Use a new output path for each run; `--max-new-tokens`, `--seed`,
`--partition`, and `--time` are available. Partition and wall-time options apply only
when submitting a new allocation. The default uses regular GPU partitions for two
hours. `scancel JOB_ID` explicitly ends a session when you are finished with it.

For a one-shot allocation that exits immediately after evaluation, the older
`sbatch --account=pi_ref4 scripts/validate_bouchet.sbatch` remains available.
Generate `data/pilot-v1` first with the prepare command above. The startup script
`scripts/bouchet_setup.sh` stores the Python environment, package caches, model
weights, and temporary downloads under `/nfs/roberts/scratch/pi_ref4/$USER/acg-rl`
(override with `ACG_SCRATCH`). Every startup restores missing dependencies and
checks/downloads the pinned model snapshot, so scratch purging is recoverable.
It also installs a managed Python 3.11.11 runtime with development headers under
scratch, since PyTorch/Triton needs `Python.h` during inference. Set `ACG_PYTHON`
to override it with another Python installation that includes its headers.
It requires network access to PyPI, GitHub (for Python), and Hugging Face when files
are missing. Keep the dataset manifests and small result reports in the repository
workspace.

Generation is greedy and uses Qwen's chat template with `enable_thinking=False`.
The generic CLI and one-shot script retain their original 256-token default; the
reusable Bouchet launcher uses 2,048 because the initial pilot exhausted 256 tokens
on every puzzle. Always record the chosen budget when comparing runs.
This is one explicit baseline protocol, not a claim that it
is the strongest Qwen setup. Compare a reasoning-enabled protocol separately if needed,
then freeze the chosen decoding settings across methods. Answers must contain exactly
one `<answer>0 1 2</answer>` block with the correct number of symbols.

## Learning value and evaluation splits

The TA identified reward hacking: rewarding training-batch accuracy would teach the
selector to request easy examples. Here its proposed signal is:

```text
learning value = hard-dev accuracy AFTER a solver update
               - hard-dev accuracy BEFORE that update
```

The evaluations use the same frozen puzzles and decoding settings. Negative gains
remain negative. Reports also expose gain per 1,000 training tokens and a paired
bootstrap interval. Use raw gain for equal-size training blocks; investigate normalized
gain for unequal blocks after agreeing on token accounting.

| Split | Purpose | Used to update selector? |
| --- | --- | --- |
| `train` | Solver GRPO rollouts/updates | Training accuracy is diagnostic only |
| `hard_dev` | Paired feedback on longer-code training configurations | Yes |
| `test_id` | Final evaluation on fresh puzzles from training configurations | No |
| `test_ood` | Final evaluation on reserved joint configurations | No |

`hard_dev` is **provisionally hard by length**; base-model calibration must confirm
that it provides a useful signal. Its parameter configurations overlap training, but
its puzzle IDs do not. Entire reserved joint configurations occur only in `test_ood`.
The manifest records configuration keys and SHA-256 file hashes. Puzzle hashes ignore
clue order and generation knobs, preventing identical constraint sets crossing splits.
These are generated-data splits, not guarantees against model pretraining contamination
or all logically equivalent reformulations.

```bash
acg learning-value --before runs/before.json --after runs/after.json \
  --training-tokens 10000 --output runs/selector-signal.json
```

Both reports must come from `hard_dev`; final-test and training reports are rejected.
The selector eventually sees many hard-dev evaluations, so it can overfit that set.
Keep final tests out of the iteration loop. See [the experiment protocol](docs/experiments.md).

## Training starter and implementation boundaries

```bash
python -m pip install -e '.[train]'
python scripts/train_grpo.py --data data/pilot-v1/train.jsonl \
  --model Qwen/Qwen3-1.7B --revision MODEL_COMMIT_HASH \
  --out checkpoints/uniform-pilot --steps 20 --max-completion-length 2048
```

This optional **single-GPU static uniform-data** starter uses LoRA and TRL GRPO,
four completions per prompt, and exact-answer reward. The default completion cap is
2,048 tokens; `--max-completion-length` configures both training and the sampled audit.
The shared actual TRL sampler records every completion, reward, advantage, and token
count. See `scripts/audit_rollouts.py` and the [audit protocol](docs/reward-audit-protocol.md)
before training. A 20-step H200 run validated the pinned GPU stack; CPU CI does not
install or test model dependencies. Its peak allocated training memory was 11.35 GiB;
profile your hardware separately.

The adapter is saved under `checkpoints/uniform-pilot/adapter`. With training extras
installed, use `acg evaluate --backend hf --model /path/to/adapter ...` and pass
`--revision MODEL_COMMIT_HASH` with the same pinned base revision. Keep the
dataset, GPU/backend, prompt version, decoding settings, and token cap matched for
before/after comparisons.

For the bounded selective-training screen, the trainer now accepts
`--target-completion-tokens 400000 --lr-scheduler-type constant --steps 40`.
It charges complete generated groups, stops at the next optimizer boundary, saves
the optimizer/RNG checkpoint, and reports overshoot and unused rollout tokens.
The historical default remains a fixed-step run with a linear schedule. Automatic
resumption of the cumulative accounting ledger is not implemented; use fresh runs.

`scripts/run_comparison.py --out runs/selection-screen-s43` runs unchanged-base and
disabled-adapter controls, a one-step budget smoke test, and the predeclared
seven-versus-five comparison for seed 43. It restores checksummed training and
development inputs from the archive and never evaluates final tests. It requires
an allocated GPU and clean, committed code. Add `--smoke-only` to stop after the
controls and training/checkpoint smoke check. Reports include full, retained-five,
and excluded-two development gains; unmatched token costs are labeled explicitly.
This single-seed screen is not the full multi-seed experiment or a curriculum result.

Submit `scripts/compare_bouchet.sbatch` with your account and partition, a fresh
`ACG_RUN_OUT`, and your own `ACG_SCRATCH` path. The job exits after its planned work
and has a 5.5-hour wall-time ceiling. It stops on failed controls or training errors.
Prepare the environment before allocating a GPU to avoid charging downloads to it.

Implemented CPU pieces: deterministic generation, exact verifier, split manifests,
evaluation CLI, paired learning-value checks, and four selector prototypes:

- **Uniform:** fixed equal probability over legal training configurations.
- **Scalar:** fixed weights proportional to log secret-code search-space size.
- **Independent:** additive per-dimension EWMA values; no interaction terms.
- **Joint:** EWMA value per complete configuration.

Adaptive selectors use softmax with an exploration floor. They are initial bandit
baselines, not a completed learned curriculum experiment.

The prepared [joint-versus-uniform protocol](docs/joint-vs-uniform-protocol.md) compares
Juliano's original joint selector with a trained uniform baseline on the same fixed pool.
`--data-mode fixed-pool` permits frozen training puzzles to recur across batches, while
keeping development/test puzzles excluded. It retains all seven configurations. This is
an explicit alternative to the original fresh-only protocol below, not a silent fallback.
Generate a CPU-only plan (this never submits a job):

```bash
python scripts/prepare_joint_comparison.py --benchmarks data/calibration-v1 \
  --runs-root runs/joint-vs-uniform-s43 --out runs/joint-vs-uniform-plan.json
```

The adaptive entrypoint `scripts/train_curriculum.py` in its default fresh mode connects configuration selection,
fresh task generation, an isolated training block, paired frozen-development gain, and
selector update. Uniform, independent, and joint strategies share this controller.
It calls `trainer.train()` once, preserving the live solver, Adam state, scheduler, and
training RNG across blocks. The four-completion groups are replaced with fresh tasks
only when TRL generates a new rollout batch. All benchmark puzzle IDs and reserved OOD
configurations are excluded from online training. Final tests are read only to validate
their manifests and exclude their puzzle IDs; they are never scored or used as feedback.

Run `scripts/check_curriculum_data.py --benchmarks data/calibration-v1 --steps 6
--out runs/data-preflight.json` on CPU before requesting a GPU. **The present calibration
manifest fails this preflight:** length 3 / symbols 3 / no repeats has exactly 24 canonical
puzzles reachable by this generator; all 24 already occur in its frozen train/dev/test
files. No fresh puzzle remains under the all-frozen-ID exclusion rule. The controller
preserves that rule and fails before loading a model. Other tiny configurations can also
exhaust after longer training. Selecting a new training grid or a different policy on
reusing existing training puzzles is an explicit protocol decision, not an automatic fix.
This does not affect the static comparison, which intentionally uses frozen training rows.

For a future allocated-GPU operational pilot with a feasible, frozen benchmark manifest,
after committing the code:

```bash
python scripts/train_curriculum.py --benchmarks data/FEASIBLE-FROZEN-BENCHMARK \
  --out runs/curriculum-joint-s43 --strategy joint --seed 43 \
  --selector-seed 43 --generation-seed 1043 --steps-per-block 2 --steps 6 \
  --target-completion-tokens 100000
```

Supply all four checksum-verified splits and the original manifest in `--benchmarks`.
Use the same frozen data, seeds, block size, token target, step ceiling, and execution
settings when later comparing strategies. The token target is a soft boundary: the
current optimizer update finishes, and its full generated cost is charged. Evaluation
tokens are recorded separately and do not consume the training-token budget. Record
allocated GPU time as well; equal training tokens do not imply equal total compute.

Each block records its chosen configuration, before/after checkpoint hashes and complete
development reports, negative or zero gain, selection probabilities, task IDs, and costs.
The prior post-report becomes the next pre-report only when checkpoint, dataset and
evaluation protocol match. Actual training still receives only exact puzzle rewards;
selector feedback receives paired development accuracy change. The update is associated
with that block, not a causal estimate of superiority over unchosen configurations.

CPU fixtures cover continuation, attribution, zero/negative gains, stopping, and leakage.
This controller has **not yet passed a real GPU smoke run**. Multi-block GPU validation,
automatic restart from saved optimizer/controller/RNG state, matched strategy experiments,
and analysis plots remain milestones. Existing checkpoints preserve artifacts, but the
entrypoint rejects resumption and requires a fresh output directory. Do not interpret a
successful operational pilot as evidence that an adaptive curriculum improves learning.

## Repository map

```text
configs/default.json       Pilot grid and OOD combinations
src/acg_rl/tasks.py        Generator, exhaustive solver, prompt, verifier
src/acg_rl/data.py         Frozen disjoint datasets and manifests
src/acg_rl/evaluation.py   Model adapter, metrics, paired development gain
src/acg_rl/selectors.py    Four curriculum selector prototypes
src/acg_rl/curriculum.py   Controller, fresh-task exclusions, continuity checks
src/acg_rl/cli.py          prepare / evaluate / learning-value
scripts/train_grpo.py     Audited static LoRA + GRPO pilot
scripts/train_curriculum.py Persistent-solver adaptive block runner
scripts/audit_rollouts.py Train-only sampled-reward audit
scripts/prompt_ablation.py Paired versioned-prompt development comparison
tests/                    CPU correctness and leakage checks
docs/                     Experiment protocol and development milestones
.github/workflows/ci.yml  Python 3.11/3.12 lint, formatting, and tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the shared workflow and
[the roadmap](docs/roadmap.md) for sensible first contributions. Generated data, model
weights, checkpoints, and run outputs are gitignored. Share configs, manifests, and
small reviewed summary artifacts rather than committing bulk outputs. Runtime dependency
ranges live in `pyproject.toml`; `uv.lock` pins the resolved development environment.

The authorized GPU pilot is orchestrated by `scripts/run_joint_comparison.py` and
`scripts/joint_comparison_bouchet.sbatch`. Prepare the validation-only manifest with
`python scripts/prepare_curriculum_smoke.py --source data/calibration-v1 --out data/curriculum-smoke14`
on CPU first. The runner requires a successful two-block GPU audit before starting
uniform and joint arms on the full development set. It saves stage logs, checkpoint
reports, independent audits and a comparison summary, and stops on any failure.
