# Predicting which puzzles produce mixed rollout groups

This retrospective replay uses all training groups from the 8B and 14B uniform and adaptive runs at learning rate 5e-5. Each prediction precedes access to that update's rewards. The original adaptive logits are reproduced to the precision of the saved training log. Lower Brier scores indicate better forecasts.

| Run | Mixed / total groups | Binomial Brier | Pooled Brier | Per-cell Brier | Direct logistic Brier |
|---|---:|---:|---:|---:|---:|
| v2-8b-lr5e5-uniform | 618 / 2048 | 0.1573 | 0.2115 | 0.1395 | 0.1348 |
| v2-8b-lr5e5-joint_lr | 888 / 1280 | 0.2254 | 0.2140 | 0.1899 | 0.1852 |
| v2-14b-lr5e5-uniform | 579 / 2336 | 0.1250 | 0.1863 | 0.1118 | 0.1050 |
| v2-14b-lr5e5-joint_lr | 923 / 1488 | 0.2603 | 0.2325 | 0.2016 | 0.1932 |

Across 7,152 observed groups, the sample-weighted Brier scores were 0.1803 for the binomial forecast, 0.2081 for the pooled forecast, 0.1524 for per-cell counts and 0.1462 for direct logistic regression.

For 7,061 groups, no earlier training update in that run had seen the puzzle ID. On those groups, the four Brier scores in the same order were 0.1825, 0.2097, 0.1541 and 0.1479.

The binomial model uses the existing logistic success estimate for each cell and the exact eight-draw formula. The pooled model predicts from the decayed global mixed rate. The per-cell comparison uses one mixed-group label per puzzle, independent counts per cell, the same decay and a Beta(1, 1) prior. The direct logistic model uses the same attribute interactions as the existing logistic selector, with one mixed-group label per puzzle. All models start from empty training evidence. The analysis measures forecasting performance under the recorded policies. A change in held-out solving requires a training comparison.

If independent attempts on a given puzzle succeed with probability q, a group of eight is mixed with probability g(q) = 1 − q⁸ − (1 − q)⁸. This function is concave. Across puzzles with different success probabilities, g applied to the cell mean therefore gives an upper bound on the mean probability of a mixed group. Forecast error can also reflect changes in the policy and estimation error.

DAPO filters groups after sampling their rewards. GRESO uses the reward history of a particular prompt to filter before rollout. Aperture uses a probe model to estimate split probabilities for a prompt pool. Here the generator supplies fresh puzzles and both direct models learn from earlier puzzles with shared attributes. The 8B follow-up tests whether selecting those attributes changes held-out solving at a fixed sampled-token budget. [DAPO](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf) · [GRESO](https://proceedings.neurips.cc/paper_files/paper/2025/file/b42fb82fc3ffb88b872c4714f093875d-Paper-Conference.pdf) · [Aperture](https://arxiv.org/abs/2610.25325)

## Within-cell variation at the final checkpoint

Each held-out cell has 24 puzzles with four evaluation responses per puzzle. The reference column is the exact expected mixed fraction after randomly assigning the observed binary outcomes within each cell, conditional on its success total. The observed column keeps attempts grouped by their actual puzzle.

| Run | Observed mixed | Expected after within-cell permutation |
|---|---:|---:|
| v2-8b-lr5e5-uniform | 17.36% | 18.92% |
| v2-8b-lr5e5-joint_lr | 23.61% | 30.66% |
| v2-14b-lr5e5-uniform | 11.81% | 15.08% |
| v2-14b-lr5e5-joint_lr | 2.78% | 3.34% |

Rebuild from the project root with NumPy installed.

```bash
PYTHONPATH=src python scripts/v2_mixed_replay.py --bundle results/v2-completed-2026-11-28
```
