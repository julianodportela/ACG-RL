# Transfer of the saved policies to 144 fresh puzzles

Complete measurements are available for 2/4 policies. Each has all 576 responses across six held-out cells. Every terminal answer was rescored from the original text. Shorter budgets use the actual token prefixes of the 24,576-token generations.

| Policy | Correct at 8,192 | At 12,288 | At 16,384 | At 24,576 |
|---|---:|---:|---:|---:|
| 8b-uniform | 465 | 522 | 543 | 546 |
| 8b-joint_lr | — | — | — | — |
| 14b-uniform | — | — | — | — |
| 14b-joint_lr | 538 | 566 | 570 | 572 |

The 144 puzzles span 129 distinct structures under symbol and position relabeling. A supplementary 16,384-token interval resamples whole structures within each cell, keeping all member puzzles together and preserving the accuracy estimand.

## What happened to the responses capped at 16,384 tokens?

| Policy | Capped at 16,384 | Correct at 24,576 | Wrong | Still capped | Invalid | Total extra tokens | Accuracy gain, points [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8b-uniform | 23 | 3 | 18 | 2 | 0 | 65,534 | +0.52 [+0.00, +1.22] |
| 14b-joint_lr | 4 | 2 | 2 | 0 | 0 | 13,109 | +0.35 [+0.00, +0.87] |

Extra tokens and accuracy gains use all responses. The paired budget-change and structure-resampling analyses were added after the first uniform result and before either within-size effect was available.

The JSON includes the common 109-puzzle structural sensitivity and the counts for each cell. Each policy directory contains the scored rows, model and adapter identity, and source chunk hashes. The independent-seed training runs are reported separately. [Numerical results](results.json) · [Study protocol](../README.md)

Replay this table with `PYTHONPATH=src python scripts/v2_saved_readout.py` from the repository root. On Bouchet, pass `--runs PATH_TO_RUNS` to capture completed policies.
