# Running ACG-RL

For the v2 production experiments, see the [transfer study commands](../results/v2-transfer-2026-11-28/README.md#running-on-bouchet). The [seed-0 results](../results/v2-completed-2026-11-28/README.md#reproduction) can be rebuilt from the archived rows on CPU.

This guide describes current entrypoints. It does not start a new experiment.
Read [status](status.md), [method](experiments.md) and [roadmap](roadmap.md) before choosing a run.
All commands below are relative to a Git checkout of the repository and use fresh output paths.

The November 15 frozen comparison evaluated the base and update-50 adapter on the
reserved structural holdout, with zero optimizer updates. The guide contains the
measured-cost rationale, cluster command and results. [Frozen final test](solver-final-test-v3.md)

The completed
[viability matrix](model-viability-matrix.md), [focused follow-up](calibration-focused.md)
and [initial screen](calibration.md) remain historical calibration protocols.

Future learning runs prefer H200 and H100. The solver-pilot launcher defaults to
`gpu_h200` with `h200:1`; an H100 submission overrides both with `--partition=gpu_h100`
and `--gpus=h100:1`. Slurm selects the hostname. The [v3 guide](solver-pilot-v3.md)
contains both commands.

## Local CPU setup

Python 3.11+ is required. The locked environment used by CI is:

```bash
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
```

Alternatively, create a virtual environment and install `python -m pip install -e '.[dev]'`.
That follows the dependency ranges rather than reproducing the uv lock exactly.
The CPU core imports model/training dependencies only inside their GPU entrypoints.

## Prepare calibration data and controls

```bash
uv run --no-sync acg prepare --config configs/calibration-v1.json --out data/calibration-v1
uv run --no-sync acg evaluate --data data/calibration-v1/hard_dev.jsonl \
  --backend oracle --output runs/calibration-oracle.json
uv run --no-sync acg evaluate --data data/calibration-v1/hard_dev.jsonl \
  --backend invalid --output runs/calibration-invalid.json
```

This generates 56 train, 56 development, 56 ID-test and eight OOD-test puzzles.
Oracle and invalid controls should score 100% and 0%. Do not interpret them as model results.
The original `configs/default.json` creates the harder historical pilot-v1 grid; it is not
the grid used in the completed adaptive comparison.

For exact historical inputs, the [calibration bundle](../results/calibration-2026-10-18/README.md)
contains all four splits and a manifest. Verify the inventory and extract into a fresh
directory/checkout to avoid replacing local results. Expected calibration hashes are:

```text
train:    7880ce74988cbc49ba7bbda86d0973cd5a77a4a029730b33638be1eeac773878
hard_dev: 88031b20fff72f86a5ef7958cbf2761c039c4ba8fac8f20d5b1c97d2cf3d79d3
```

## CPU-only adaptive preparation

With all four calibration splits present, prepare the deterministic 14-puzzle
validation-only development subset:

```bash
uv run --no-sync python scripts/prepare_curriculum_smoke.py \
  --source data/calibration-v1 --out data/curriculum-smoke14
```

Generate a plan for the historical fixed-pool pilot without submitting a GPU job:

```bash
uv run --no-sync python scripts/prepare_joint_comparison.py \
  --benchmarks data/calibration-v1 --runs-root runs/joint-uniform-reproduction \
  --out runs/joint-uniform-plan.json
```

The generated plan freezes the historical 120,000-token, three-block protocol.
Its embedded job/budget constraints are historical preparation text; use
[the protocol record](joint-vs-uniform-protocol.md) for the completed run's settings
and [the roadmap](roadmap.md) for current priorities. The planner does not authorize or submit work.

To diagnose fresh-only generation feasibility:

```bash
uv run --no-sync python scripts/check_curriculum_data.py \
  --benchmarks data/calibration-v1 --steps 6 --out runs/freshness-preflight.json
```

**This exits nonzero on the existing calibration grid.** One configuration has 24 reachable
canonical puzzle IDs, all already reserved across frozen splits. The report diagnoses data
exhaustion, not a model error. The completed adaptive pilot used explicit `fixed-pool` mode,
which permits training-row reuse across batches. Changing to fresh mode requires a feasible
new benchmark or task-space design; do not silently remove configurations.

## Choose the evaluation path

| Entry point | Intended use |
| --- | --- |
| `acg evaluate --backend hf --model ...` | Generic base/local-model evaluation and basic metadata |
| `scripts/evaluate_checkpoint.py` | Pinned base/adapter evaluation and unchanged/disabled-adapter controls |
| `scripts/train_curriculum.py` | Evaluate the current live solver at each controller feedback boundary |
| `scripts/evaluate_bouchet.py` | Reusable base-model GPU session only; cannot select a trained adapter |
| `scripts/prompt_ablation.py` | Versioned prompt comparison; not a solver-learning comparison |

GPU dependencies can be installed with `uv sync --locked --extra dev --extra train`.
Within an allocated GPU environment, checkpoint evaluation supports:

```bash
python scripts/evaluate_checkpoint.py --data data/calibration-v1/hard_dev.jsonl \
  --controls --out runs/evaluation-controls
python scripts/evaluate_checkpoint.py --data data/calibration-v1/hard_dev.jsonl \
  --adapter checkpoints/uniform-pilot/adapter --out runs/adapter-evaluation
```

The adapter example expects an existing static-training output, including its run config.
Use the controller's saved evaluations for adaptive-run checkpoints. Never label a base-session
report as an adapter evaluation merely by changing its output filename. The generic CLI
defaults to 256 new tokens; the checkpoint evaluator and adaptive protocol use 2,048.
Pass caps explicitly when comparing generic reports.

## GPU training and orchestration

| Script | Behavior |
| --- | --- |
| `train_grpo.py` | Static-pool training; supports token target and linear/constant schedule |
| `train_curriculum.py` | Persistent block training with uniform, independent or joint selection |
| `run_joint_comparison.py` | Audited validation followed by the historical uniform/joint pair |
| `audit_curriculum_run.py` | Verify saved fixed-pool curriculum artifacts, including external checkpoint files |
| `run_comparison.py` | Separate historical full-space versus active-five static-mixture screen |

Inspect each script's `--help` before a new run. Accepted comparison runs require a clean,
committed source checkout and their frozen inputs. Adaptive runs require a fresh output
directory, the pinned Qwen model, a 2,048-token cap and constant learning rate.
`--train-micro-batch-size` (default 4) shrinks the per-forward batch in the loss pass
for long completions; gradient accumulation keeps the effective batch fixed. Under the
default `bnpo` loss this also changes token weighting, so runs that must stay comparable
to earlier records should keep the default and pin a GPU with enough memory instead
(the 16k cap needs an H200 at the default).
The entrypoint does not support interrupted-run resume. Generated token targets are soft
boundaries; whole optimizer updates can overshoot. Record actual costs and failed work.

The old adaptive pilot can be orchestrated inside an allocated GPU shell with
`python scripts/run_joint_comparison.py --out runs/joint-uniform-reproduction`,
after preparing both full and smoke benchmarks. `--validation-only` stops after integration
validation; `--validated-run PATH` requires audited, code-compatible prior validation.
These are reproduction entrypoints, not the proposed identical-block replay diagnostic,
which has not yet been implemented as a dedicated runner.

## Yale Bouchet environment

`scripts/bouchet_setup.sh` restores the locked environment and pinned model in purgeable
scratch. Set your own `ACG_SCRATCH`; set `ACG_INSTALL_TRAIN=1` for training extras.
It clears inherited `PYTHONPATH` before setup, incorporating the fix needed on the cluster.
The script uses a managed Python 3.11.11 with development headers unless `ACG_PYTHON`
is supplied. It needs package/model network access when caches are missing.

`scripts/joint_comparison_bouchet.sbatch` wraps the historical paired runner, requests one
A5000 and has an eight-hour wall-time ceiling. It requires a fresh `ACG_RUN_OUT`.
Supply your own account/partition and choose resources for the actual new run.
`scripts/compare_bouchet.sbatch` wraps the separate static-mixture screen.
Prepare dependencies/data before allocating a GPU where practical.

The reusable base evaluator retains its allocation/model until wall-time expiry or operator
cancellation; one-shot training/comparison wrappers exit after planned work. Historical
per-run budget approvals are recorded as provenance, not standing approval for future jobs.
