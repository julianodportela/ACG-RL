# Transfer of the saved policies to 144 fresh puzzles

Complete measurements are available for 4/4 policies. Each has all 576 responses across six held-out cells. Every terminal answer was rescored from the original text. Shorter budgets use the actual token prefixes of the 24,576-token generations.

| Policy | Correct at 8,192 | At 12,288 | At 16,384 | At 24,576 |
|---|---:|---:|---:|---:|
| 8b-uniform | 465 | 522 | 543 | 546 |
| 8b-joint_lr | 423 | 503 | 524 | 531 |
| 14b-uniform | 485 | 550 | 559 | 563 |
| 14b-joint_lr | 538 | 566 | 570 | 572 |

Paired differences in percentage points with 95% puzzle-bootstrap intervals.

- 8b at 16,384 tokens -3.30 [-5.90, -0.69] and at 24,576 tokens -2.60 [-5.21, -0.17].
- 14b at 16,384 tokens +1.91 [+0.52, +3.47] and at 24,576 tokens +1.56 [+0.35, +2.95].
- 14b minus 8b at 16,384 tokens +5.21 [+1.91, +8.85] and at 24,576 tokens +4.17 [+1.04, +7.47].

The 144 puzzles span 129 distinct structures under symbol and position relabeling. A supplementary 16,384-token interval resamples whole structures within each cell, keeping all member puzzles together and preserving the accuracy estimand.

- 8b, -3.30 [-6.08, -0.69] with structure resampling.
- 14b, +1.91 [+0.52, +3.47] with structure resampling.
- 14b minus 8b, +5.21 [+1.77, +8.85] with structure resampling.

## What happened to the responses capped at 16,384 tokens?

| Policy | Capped at 16,384 | Correct at 24,576 | Wrong | Still capped | Invalid | Total extra tokens | Accuracy gain, points [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8b-uniform | 23 | 3 | 18 | 2 | 0 | 65,534 | +0.52 [+0.00, +1.22] |
| 8b-joint_lr | 42 | 7 | 28 | 7 | 0 | 202,722 | +1.22 [+0.52, +2.08] |
| 14b-uniform | 14 | 4 | 8 | 2 | 0 | 60,576 | +0.69 [+0.00, +1.56] |
| 14b-joint_lr | 4 | 2 | 2 | 0 | 0 | 13,109 | +0.35 [+0.00, +0.87] |

Extra tokens and accuracy gains use all responses. The paired budget-change and structure-resampling analyses were added after the first uniform result and before either within-size effect was available.

- Change in the 8b contrast from 16,384 to 24,576 tokens, +0.69 [-0.17, +1.74].
- Change in the 14b contrast from 16,384 to 24,576 tokens, -0.35 [-1.39, +0.52].
- Change in the 14b minus 8b contrast from 16,384 to 24,576 tokens, -1.04 [-2.60, +0.35].

The JSON includes the common 109-puzzle structural sensitivity and the counts for each cell. Each policy directory contains the scored rows, model and adapter identity, and source chunk hashes. The independent-seed training runs are reported separately. [Numerical results](results.json) · [Study protocol](../README.md)

Replay this table with `PYTHONPATH=src python scripts/v2_saved_readout.py` from the repository root. On Bouchet, pass `--runs PATH_TO_RUNS` to capture completed policies.
