# Real-data results: ACG against uniform prompt sampling

This folder holds the final evaluations of the 76 completed training runs on real data, all re-evaluated with grader
`acg-real-grade-3` (commit `f50a3ab`) on regenerated samples. Qwen3-0.6B and Qwen3-1.7B were trained with LoRA (rank 64) and
group-relative policy updates on four public datasets at fixed training-token budgets. Prompts were chosen by ACG, by
uniform sampling or by one of four curricula from the literature. Training rewards used grader version 2 in every run.

Every final adapter and both untrained models were evaluated with 16 samples per problem at temperature 0.6 and
top-p 0.95, without thinking, with an answer cap of 4,096 tokens (1,024 for GSM8K). The sets are:

| Training data | Dev set | Test set | Also evaluated |
|---|---|---|---|
| MATH train split | 1,075 MATH test problems outside MATH-500, balanced over subject and level | MATH-500 | AIME 2024, AIME 2025, AMC 2023 |
| DeepScaleR | 500 held-out problems | 500 other held-out problems | MATH-500, AIME 2024, AIME 2025, AMC 2023 |
| Polaris | 500 held-out problems | 500 other held-out problems | MATH-500, AIME 2024, AIME 2025, AMC 2023 |
| GSM8K train split | 500 held-out problems | GSM8K test (1,319) | – |

No evaluation problem occurs in any training pool (exact match after lower-casing and removing everything except
letters and digits). The full tables are in [results.md](results.md); every number there is reproduced from the files in
this folder by the command at the end.

## Main comparison

One row per setting (training data, model, token budget and learning rate). Where a method was trained both with and
without the soft overlong penalty in a setting, the variant with the higher dev mean is used. The test columns are free
of that choice. ACG is the top-25% selector. Accuracy is in percent; the number of training runs (seeds) is in
parentheses.

| Setting | Uniform | ACG | Dev: uniform → ACG | Test: uniform → ACG |
|---|---|---|---|---|
| MATH, Qwen3-1.7B, 20M tokens, lr 2e-5 | no penalty (4) | no penalty (4) | 78.51 → 81.20 (+2.68) | 77.45 → 78.93 (+1.48) |
| MATH, Qwen3-1.7B, 20M tokens, lr 1e-5 | no penalty (3) | no penalty (3) | 79.72 → 81.78 (+2.06) | 78.21 → 79.47 (+1.27) |
| MATH, Qwen3-0.6B, 10M tokens, lr 1e-5 | no penalty (3) | no penalty (1) | 66.12 → 68.18 (+2.06) | 62.60 → 65.06 (+2.47) |
| DeepScaleR, Qwen3-0.6B, 10M tokens, lr 1e-5 | no penalty (2) | no penalty (2) | 29.99 → 32.81 (+2.83) | 27.10 → 30.98 (+3.88) |
| DeepScaleR, Qwen3-0.6B, 10M tokens, lr 2e-5 | penalty (2) | penalty (1) | 28.20 → 30.27 (+2.08) | 24.62 → 27.84 (+3.22) |
| DeepScaleR, Qwen3-0.6B, 15M tokens, lr 1e-5 | penalty (1) | penalty (1) | 29.43 → 32.89 (+3.46) | 26.26 → 29.34 (+3.08) |
| DeepScaleR, Qwen3-1.7B, 30M tokens, lr 2e-5 | no penalty (1) | no penalty (1) | 49.64 → 47.94 (−1.70) | 47.01 → 43.60 (−3.41) |
| DeepScaleR, Qwen3-1.7B, 20M tokens, lr 2e-5 | penalty (1) | penalty (1) | 45.67 → 48.05 (+2.38) | 41.67 → 45.27 (+3.60) |
| Polaris, Qwen3-0.6B, 10M tokens, lr 1e-5 | no penalty (1) | penalty (1) | 15.50 → 17.45 (+1.95) | 17.07 → 19.88 (+2.80) |
| GSM8K, Qwen3-0.6B, 6M tokens, lr 1e-5 | penalty (1) | penalty (1) | 78.19 → 76.94 (−1.25) | 74.35 → 74.40 (+0.05) |

ACG is ahead in 8 of 10 settings on dev and 9 of 10 on test. The mean difference is +1.65 points on dev and +1.84 on
test. A permutation test that relabels the runs within every setting gives p = 0.0065 on dev and p = 0.015 on test
(two-sided).

For MATH with Qwen3-0.6B, the pair with the most runs is uniform without the penalty (3 runs) against ACG with the
penalty (3 runs). It gives +1.74 dev and +1.92 test, with ACG ahead in 8 of 9 run pairs on dev and 7 of 9 on test.

### Same-reward comparisons

Every comparison in which both methods were trained with the same reward, with or without the penalty:

| Setting | Reward | Runs (uniform, ACG) | Dev: uniform → ACG | Test: uniform → ACG |
|---|---|---|---|---|
| MATH, Qwen3-1.7B, 20M tokens, lr 2e-5 | no penalty | 4, 4 | 78.51 → 81.20 (+2.68) | 77.45 → 78.93 (+1.48) |
| MATH, Qwen3-1.7B, 20M tokens, lr 2e-5 | penalty | 2, 2 | 77.43 → 79.49 (+2.06) | 76.79 → 78.54 (+1.75) |
| MATH, Qwen3-1.7B, 20M tokens, lr 1e-5 | no penalty | 3, 3 | 79.72 → 81.78 (+2.06) | 78.21 → 79.47 (+1.27) |
| MATH, Qwen3-0.6B, 10M tokens, lr 1e-5 | no penalty | 3, 1 | 66.12 → 68.18 (+2.06) | 62.60 → 65.06 (+2.47) |
| MATH, Qwen3-0.6B, 10M tokens, lr 1e-5 | penalty | 1, 3 | 62.42 → 67.86 (+5.44) | 59.26 → 64.52 (+5.25) |
| DeepScaleR, Qwen3-0.6B, 10M tokens, lr 1e-5 | no penalty | 2, 2 | 29.99 → 32.81 (+2.83) | 27.10 → 30.98 (+3.88) |
| DeepScaleR, Qwen3-0.6B, 10M tokens, lr 1e-5 | penalty | 3, 3 | 26.50 → 32.06 (+5.56) | 23.45 → 28.80 (+5.35) |
| DeepScaleR, Qwen3-0.6B, 10M tokens, lr 2e-5 | penalty | 2, 1 | 28.20 → 30.27 (+2.08) | 24.62 → 27.84 (+3.22) |
| DeepScaleR, Qwen3-0.6B, 15M tokens, lr 1e-5 | penalty | 1, 1 | 29.43 → 32.89 (+3.46) | 26.26 → 29.34 (+3.08) |
| DeepScaleR, Qwen3-1.7B, 30M tokens, lr 2e-5 | no penalty | 1, 1 | 49.64 → 47.94 (−1.70) | 47.01 → 43.60 (−3.41) |
| DeepScaleR, Qwen3-1.7B, 20M tokens, lr 2e-5 | penalty | 1, 1 | 45.67 → 48.05 (+2.38) | 41.67 → 45.27 (+3.60) |
| GSM8K, Qwen3-0.6B, 6M tokens, lr 1e-5 | penalty | 1, 1 | 78.19 → 76.94 (−1.25) | 74.35 → 74.40 (+0.05) |

ACG is ahead in 10 of 12 comparisons on dev and 11 of 12 on test, with a mean difference of +2.30 and +2.33 points
(permutation p = 5.6e-05 and 3.8e-04, two-sided). Polaris has no same-reward pair.

The gains carry over to the other evaluation sets. Across the 33 differences on MATH-500 (for models trained on other
data), AIME 2024, AIME 2025 and AMC 2023 for the rows above, 26 favour ACG. The DeepScaleR 1.7B setting without the
penalty accounts for four of the seven that do not.

## What the ablations and baselines show

- On MATH with Qwen3-1.7B, removing the learnability term (alpha 0, so the index is cost alone) drops ACG below uniform:
  77.80 dev and 76.08 test against 78.51 and 77.45, and 3.40 and 2.85 points below full ACG. Removing the cost term
  (kappa 0) keeps most of the gain: 80.25 and 78.91. The learnability model carries the gain on MATH.
- On DeepScaleR with Qwen3-0.6B and lr 1e-5, cost alone matches the full method: ACG without learnability and with
  the penalty scores 32.74 dev and 28.44 test, against 32.06 and 28.80 for full ACG with the penalty. Learnability
  alone recovers part of the gain: without cost and without the penalty ACG scores 31.75 and 28.39, against 29.99 and
  27.10 for uniform and 32.81 and 30.98 for full ACG, all without the penalty.
- Choosing among the top 10% instead of the top 25% is the strongest variant on MATH with Qwen3-1.7B: 82.42 dev and
  80.50 test over two seeds, 3.91 and 3.05 points above uniform with all eight run pairs won on both sets.
- On DeepScaleR with Qwen3-0.6B and the penalty, ACG (32.06 dev, 28.80 test; 3 seeds) beats MoPPS (27.12 and 24.50;
  4 seeds) by 4.95 and 4.30 points (12 of 12 run pairs, permutation p = 0.029) and SEC (26.27 and 23.51; 3 seeds) by
  5.79 and 5.29 points (9 of 9 pairs, p = 0.1, the smallest value possible with three runs per arm).
- On MATH with Qwen3-1.7B, ACG (4 seeds) is level with MoPPS (81.63 dev, 78.59 test) and TSC (81.34, 78.78), which
  were run with one seed each, and ahead of SEC (79.01, 77.01) and the GPS acquisition rule (77.78, 76.53). The top-10%
  variant is ahead of MoPPS by 0.79 and 1.91 points and of TSC by 1.08 and 1.73.

## Robustness to the grader fix

These numbers supersede the earlier grade-2 evaluations. The dev evaluations made at the end of training used grader
2. On the same dev problems, every ACG − uniform difference in the two tables above keeps its sign under grader 3
(13 of 13 distinct comparisons). Over the main table the mean difference is +1.92 points under grader 2 and +1.65 under
grader 3, with ACG ahead in the same 8 of 10 settings. Over the same-reward table it is +2.63 and +2.30, with ACG ahead
in the same 10 of 12 comparisons. The grade-3 answers were regenerated rather than re-graded: only 1.3% of the
run-problem pairs received identical response lengths. Per-run dev accuracy changed by −0.07 points on average (from
−1.23 to +0.72). Re-grading the untrained models' stored answers with grade 3 changed no evaluation set by more than
0.25 points. [results.md](results.md) lists every run and every comparison under both graders.

## Where ACG does not win

- DeepScaleR with Qwen3-1.7B at 30M tokens without the penalty: −1.70 dev and −3.41 test, one run per arm, and lower on
  MATH-500, AIME and AMC as well. With the penalty at 20M tokens ACG is ahead by 2.38 and 3.60, but uniform without the
  penalty at 30M (49.64 and 47.01) stays above ACG with the penalty at 20M (48.05 and 45.27). Those two runs used
  different budgets, so they are not a matched pair.
- GSM8K with Qwen3-0.6B: −1.25 dev, +0.05 test, one run per arm.
- On MATH with Qwen3-1.7B, ACG with the top-25% rule is not separated from MoPPS or TSC.

## Caveats

- Arms have between one and four training runs. The bracketed intervals in [results.md](results.md) resample problems
  and cover evaluation noise only. Training-seed variance enters only through the permutation tests over runs, whose
  smallest possible p is coarse with few runs (0.029 for four against four, 0.1 for three against three).
- The soft overlong penalty (weight 0.5, applied from 75% of the cap) lowers uniform's accuracy in the settings where
  uniform was also run without it: MATH with Qwen3-1.7B (−1.09 dev), MATH with Qwen3-0.6B (−3.70) and DeepScaleR with
  Qwen3-0.6B at lr 1e-5 (−3.49). At lr 2e-5 on DeepScaleR it raises uniform's accuracy by 5.56. The main comparison
  therefore lets each method use its better variant, and the same-reward comparison is reported alongside.
- Within a setting, all runs share the model and its revision, the training data, the token budget, the learning
  rate (except the arm labelled "Uniform, lr 2e-5"), the group size, prompts and tokens per step, the sampling
  temperature, the answer cap and the LoRA settings. Runs of one arm also share the selector settings and the penalty.
  `scripts/real_results.py export` checks all of this. Early runs predate three later training options: loss
  normalisation, several updates per step and length shaping. Those options are off by default, which reproduces the
  earlier code. Early runs evaluated every 5M training tokens and later ones every 2.5M. The runs used several GPU types
  (A40, L40S, RTX PRO 6000, H100, H200 and B200), recorded per run in `runs.json`.
- `r7-math-q17-v2-s2` was launched with a 10M budget and extended to 20M from its checkpoint. Its `config.json` still
  records 10M. The learning rate is constant, so the budget only sets where training stops. It trained 20,081,180
  tokens, like the other runs of its setting.

## Files

- `design.json`: settings, arms, the runs of every arm, the comparisons and the two combined tests.
- `runs.json`: for every run, the training configuration (paths relative to the cluster workspace), the tokens and
  steps trained, the evaluation settings and a per-set summary with the SHA-256 of the source evaluation file.
- `finals.jsonl.gz`: one line per run, evaluation set and problem (133,207 lines). Each line holds the number of
  correct samples out of 16, the response length of each sample, the grader's verdict per sample and the extracted
  answers.
- `grade2_dev.jsonl.gz`: the grade-2 dev evaluation made at the end of training for every run (61,160 lines), with
  the number of correct samples out of 16 and the response length of each sample. It feeds the grader comparison.
- `results.md` and `results.json`: every table, generated by `scripts/real_results.py report`.

To regenerate `results.md` and `results.json` from the four data files and confirm that they match byte for byte, run
the following from the repository root. It takes a few seconds on a CPU.

```bash
uv sync --locked --extra analysis
uv run --no-sync python scripts/real_results.py report results/real-2026-12-12 --check
```

`scripts/real_results.py export --runs <workspace>/runs --design results/real-2026-12-12/design.json` rebuilds
`runs.json`, `finals.jsonl.gz` and `grade2_dev.jsonl.gz` from the run directories on the cluster.
