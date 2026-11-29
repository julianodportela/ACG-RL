# Predicting which puzzles produce mixed rollout groups

This retrospective replay uses all training groups from the 8B and 14B uniform and adaptive runs at learning rate 5e-5. Each prediction precedes access to that update's rewards. The original adaptive logits are reproduced to the precision of the saved training log. Lower Brier scores indicate better forecasts.

| Run | Mixed / total groups | Binomial Brier | Pooled Brier | Direct Brier |
|---|---:|---:|---:|---:|
| v2-8b-lr5e5-uniform | 618 / 2048 | 0.1573 | 0.2115 | 0.1348 |
| v2-8b-lr5e5-joint_lr | 888 / 1280 | 0.2254 | 0.2140 | 0.1852 |
| v2-14b-lr5e5-uniform | 579 / 2336 | 0.1250 | 0.1863 | 0.1050 |
| v2-14b-lr5e5-joint_lr | 923 / 1488 | 0.2603 | 0.2325 | 0.1932 |

Across 7,152 observed groups, the sample-weighted Brier scores were 0.1803 for the binomial forecast, 0.2081 for the pooled forecast and 0.1462 for the direct forecast.

The binomial model uses the existing logistic success estimate for each cell and the exact eight-draw formula. The pooled model predicts from the decayed global mixed rate. The direct model uses the same attribute interactions as the existing logistic selector, with one mixed-group label per puzzle. All models start from empty training evidence. The analysis measures forecasting performance under the recorded policies. A change in held-out solving requires a training comparison.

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
