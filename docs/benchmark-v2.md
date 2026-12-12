# Benchmark v2: five disjoint data roles over selected cells

Status: frozen at `data/benchmark-v2/` — cells l2-s3-rep, l2-s4-norep,
l2-s4-rep, l3-s3-rep, l3-s4-norep (cap 16384), OOD holdout l3-s4-rep.

`scripts/prepare_benchmark_v2.py` freezes a benchmark directory shaped like
`data/calibration-v1` but with five roles instead of four:

| File | Role | Consumer |
| --- | --- | --- |
| `train.jsonl` | Fixed training pool / exclusion set | `FixedTrainingPool`, `FreshTaskStream` |
| `hard_dev.jsonl` | Selector development split | Controller dev evaluations |
| `feedback.jsonl` | Frozen paired selector feedback | `FeedbackSet` via `--feedback-tasks` |
| `test_id.jsonl` | Fresh reserved in-distribution test | Final scoring only |
| `test_ood.jsonl` | Held-out cell | Final scoring only |

## Structure-disjoint partitioning

Calibration-v1 generated each split independently and guaranteed only distinct
puzzle IDs. Benchmark v2 generates one pool per cell and assigns whole
`structure_id` groups to a single role, so no clue structure appears in two
roles. Remaining groups stay quarantined. Validation runs at freeze time
(`validate_benchmark_v2`): `Benchmarks.load`, `FeedbackSet.load`, and a
pairwise structure-leakage check across all five roles.

## Per-cell puzzle support

Distinct solvable puzzles per cell are bounded by the clue-set space. Measured
after 20,000 generation attempts:

| Cell | Distinct puzzles | Note |
| --- | ---: | --- |
| l2-s3-rep | 537 | saturated anchor |
| l2-s3-norep | 54 | |
| l2-s4-norep | 1184+ | middle difficulty |
| l2-s4-rep | 6510+ | middle difficulty |
| l3-s3-norep | 24 | 2 clue structures only |
| l3-s3-rep | 12652+ | |
| l3-s4-norep | 13138+ | frontier |
| l3-s4-rep | 19584+ | frontier |

Small cells cannot serve all roles at the default counts — l3-s3-norep's
24 puzzles in 2 structures cannot fill four structure-disjoint roles at all.
`--cell-counts` shrinks a single cell's role demands where that is wanted.

## Usage

```bash
python scripts/prepare_benchmark_v2.py \
  --cells l2-s3-rep l2-s4-norep l2-s4-rep [selected cells post-probe] \
  --ood-cell l3-s4-rep \
  --out data/benchmark-v2 \
  --seed 2042
```

Options: `--train-per-cell`/`--hard-dev-per-cell`/`--feedback-per-cell`/
`--test-id-per-cell`/`--test-ood-per-cell` (defaults 28/8/8/8/8),
`--pool-per-cell` (default 160, auto-raised to 2x the per-cell demand),
`--cell-counts '{"slug": {"role": n}}'` per-cell overrides, `--seed`.

The script refuses to overwrite an existing directory: a new freeze means a
new folder. The manifest records the seed, cells, counts, per-cell pool sizes
and per-artifact coverage descriptions (structures, secret balance, realized
clue counts, zero-feedback patterns).

The frozen set uses cap 16384 for training and evaluation: the probe showed
the l3-s4 frontier cells are cap-starved at 8192 (28% accuracy, ~70% capped)
but trainable at 16384 (47-59%, ~20-38% capped).
