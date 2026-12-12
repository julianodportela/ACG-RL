# Completed November seed-0 runs

Verified 24 completed training runs and 96,768 final response records against the frozen puzzle IDs and saved summaries. The historical archive includes base screens, training ledgers, compact rollout and evaluation rows, model configs, adapter identities, source hashes and scheduler records.

An additional audit rescored all 96,768 final answers from their original completion text, model chat templates and recorded generation-stop flags. It found 0 terminal scoring discrepancies. The full response chunks, training journals and loadable adapters are preserved on Bouchet under `runs/v2-completed-2026-11-28/raw/`. [Text-rescoring record](text-rescore.json)

The ledger also contains 2 partially trained runs and 9 submitted arms with no recorded training steps.

The 26 available rollout journals contain 17,852 distinct training puzzle IDs. All were disjoint from the 1,248 original evaluation and extrapolation puzzles. Every logged training cell belonged to its run's allowed split.

The six held-out cells contain 24 puzzles each and four responses per puzzle. The intervals below resample paired puzzles within their original cells. They describe evaluation uncertainty conditional on this training seed. Device types and code versions can differ among historical runs.

| Model | Optimizer LR | Uniform correct / 576 | Adaptive correct / 576 | Adaptive minus uniform, points [95% interval] |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 2e-05 | 304 | 297 | -1.22 [-5.90, +3.30] |
| Qwen3-1.7B | 5e-05 | 220 | 200 | -3.47 [-8.85, +2.08] |
| Qwen3-14B | 5e-05 | 551 | 571 | +3.47 [+1.39, +5.56] |
| Qwen3-4B | 2e-05 | 464 | 405 | -10.24 [-14.93, -5.90] |
| Qwen3-8B | 2e-05 | 517 | 502 | -2.60 [-5.21, +0.17] |
| Qwen3-8B | 5e-05 | 544 | 515 | -5.03 [-7.81, -2.26] |
| Qwen3.5-4B-text | 2e-05 | 563 | 564 | +0.17 [-1.22, +1.74] |

The exploratory 14B minus 8B difference in the adaptive effect was +21.35 [+15.97, +26.91] points at 8,192 tokens and +8.51 [+4.51, +12.67] at 16,384 tokens. The same puzzle resample is used across all four arms.

![At every scored answer budget, adaptive training raises held-out accuracy at 14B and lowers it at 8B. The gap is widest at 8,192 tokens.](budget-effects.png)

Each point compares joint logistic selection with uniform sampling at the same optimizer learning rate (5e-5) and training seed (0). Bars show pointwise 95% percentile intervals from 4,000 paired bootstrap draws across the 144 puzzles, stratified by held-out cell. Each puzzle has four responses per policy. [Vector figure](budget-effects.pdf) · [Numerical estimates and intervals](report.json)

### Which outcomes account for the size difference?

At the full 16,384-token cap, each sampled response has one terminal outcome. The table covers the four policies in the size comparison, with 576 attempts per row.

| Model | Training policy | Correct | Parseable wrong | Capped without a parseable answer | Invalid | Mean generated tokens |
|---|---|---:|---:|---:|---:|---:|
| 8B | Uniform | 544 | 15 | 17 | 0 | 5,286 |
| 8B | Joint logistic | 515 | 11 | 50 | 0 | 6,498 |
| 14B | Uniform | 551 | 6 | 19 | 0 | 5,250 |
| 14B | Joint logistic | 571 | 1 | 4 | 0 | 4,064 |

Of the 49 net correct responses in the 14B minus 8B interaction, 48 are accounted for by the difference in capped outcomes. The contribution from fewer capped outcomes was +8.33 [+5.21, +11.81] percentage points and the contribution from fewer parseable wrong answers was +0.17 [-1.91, +2.26]. These are arithmetic contributions to the observed accuracy difference. Whether more generation time recovers the capped answers is a separate question tested at 24,576 tokens on the fresh panel.

## All completed arms

| Run | Sampled M tokens | Optimizer updates | Mixed groups | Held-out correct at 8k / 12k / 16k | Generation + optimization hours |
|---|---:|---:|---:|---:|---:|
| v2-1.7b-additive_lr | 100.96 | 83 | 78.8% | 170 / 250 / 280 | 9.62 |
| v2-1.7b-factorized | 100.17 | 81 | 75.9% | 180 / 251 / 272 | 5.46 |
| v2-1.7b-joint | 100.47 | 84 | 76.7% | 183 / 241 / 271 | 5.46 |
| v2-1.7b-joint-mask | 100.33 | 76 | 77.8% | 54 / 128 / 187 | 4.74 |
| v2-1.7b-joint_lr | 100.22 | 84 | 79.8% | 154 / 255 / 297 | 5.49 |
| v2-1.7b-joint_lr-mix50 | 100.78 | 82 | 72.6% | 182 / 267 / 305 | 7.07 |
| v2-1.7b-lr5e5-joint_lr | 100.51 | 87 | 77.9% | 154 / 194 / 200 | 5.44 |
| v2-1.7b-lr5e5-uniform | 100.13 | 87 | 69.5% | 155 / 216 / 220 | 6.78 |
| v2-1.7b-scalar | 101.03 | 86 | 77.9% | 155 / 240 / 275 | 5.47 |
| v2-1.7b-size_lr | 100.58 | 82 | 77.9% | 149 / 247 / 280 | 9.58 |
| v2-1.7b-static | 100.34 | 89 | 79.6% | 143 / 229 / 264 | 9.47 |
| v2-1.7b-uniform | 100.92 | 83 | 62.4% | 181 / 269 / 304 | 6.87 |
| v2-14b-lr5e5-joint_lr | 100.40 | 93 | 62.0% | 546 / 571 / 571 | 19.94 |
| v2-14b-lr5e5-uniform | 100.18 | 143 | 24.8% | 486 / 543 / 551 | 14.92 |
| v2-4b-joint | 100.51 | 87 | 68.1% | 373 / 435 / 449 | 11.60 |
| v2-4b-joint_lr | 100.44 | 83 | 66.3% | 338 / 390 / 405 | 11.48 |
| v2-4b-uniform | 100.43 | 120 | 38.2% | 389 / 450 / 464 | 9.41 |
| v2-8b-joint | 100.33 | 80 | 66.2% | 394 / 472 / 504 | 10.21 |
| v2-8b-joint_lr | 100.40 | 79 | 66.9% | 384 / 472 / 502 | 13.65 |
| v2-8b-lr5e5-joint_lr | 100.14 | 80 | 69.4% | 427 / 494 / 515 | 13.90 |
| v2-8b-lr5e5-uniform | 100.54 | 128 | 30.2% | 490 / 535 / 544 | 10.60 |
| v2-8b-uniform | 100.94 | 115 | 33.3% | 394 / 490 / 517 | 8.01 |
| v2-q35-4b-joint_lr | 100.03 | 98 | 52.6% | 539 / 562 / 564 | 12.76 |
| v2-q35-4b-uniform | 100.70 | 112 | 30.5% | 518 / 555 / 563 | 11.77 |

The scalar run logged one replayed update. Its committed chain agrees with the final checkpoint. The JSON records the replayed tokens and time separately from that chain.

## Reproduction

Run the command below from the project root with NumPy installed. It verifies the archive and each member checksum before reconstructing the full tables. The JSON lists unfinished arms separately and records base screens, available extrapolation results and per-cell counts.

```bash
PYTHONPATH=src python scripts/v2_closeout.py --bundle results/v2-completed-2026-11-28
```

To render the figure with Matplotlib, run `python scripts/v2_figures.py --closeout results/v2-completed-2026-11-28`. Figure preparation used the scientific-visualization procedure in [Kassis et al., Scientific Agent Skills (2026)](https://arxiv.org/abs/2609.00065).

The full-text check uses the pinned local tokenizers. On Bouchet, pass the original v2 run directory to `--raw-runs` and the durable copy destination to `--raw-out` when running `scripts/v2_rescore_texts.py --bundle results/v2-completed-2026-11-28`.

The [mixed-group replay](mixed-groups.md) scores online forecasts for the same high-learning-rate policies from the archived training groups.

Compare the [historical experiment log](../../docs/v2-experiments-2026-11-15.md) and the [prospective transfer study](../v2-transfer-2026-11-28/README.md).
