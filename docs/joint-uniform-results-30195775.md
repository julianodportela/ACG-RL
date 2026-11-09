# Juliano joint selector versus uniform: completed Mastermind pilot

> **Completed experiment record; current evidence scope.** The outcomes below are retained as reported. The raw run journals, saved reports and audit outputs for this newer comparison are not in the committed result bundles, so this documentation cleanup has not independently recomputed them. See [current status](status.md) and [roadmap](roadmap.md) for evidence gaps and the next priorities.

## Conclusion

The joint selector finished at 6/56 development puzzles correct (10.71%), versus 4/56 (7.14%) for uniform sampling. Both started at 5/56 (8.93%). The observed joint-minus-uniform difference is +3.57 percentage points, with an independently calculated paired empirical-bootstrap 95% interval of [-3.57, +10.71] percentage points. This pilot does not establish a reliable advantage for adaptive selection.

Both runs completed and passed independent audits. The result is exploratory: one training seed, a small development set reused for selector feedback, only three curriculum blocks, and unequal realized training costs. No final tests were scored.

## Design and provenance

Both arms used the same pinned Qwen3-1.7B revision (70d244cc86ccca08cf5af4e1e306ecf908b1ad5e), original prompt, LoRA/GRPO configuration, four completions per prompt, 2,048-token completion cap, constant learning rate 1e-5, training/selector seed 43, and fixed-pool sampling seed 1043. The pool contained 56 training puzzles across seven configurations; all 56 development puzzles supplied feedback. Code length, alphabet size and repetition varied; clue budget six and overlap zero were fixed. Target: 120,000 sampled completion tokens per arm, absolute feedback milestones at 40,000-token intervals, maximum 12 updates.

Uniform ran first, then joint from fresh identical initialization. Actual baseline adapter hashes and all 56 saved baseline outputs matched. Training settings matched after excluding output/log paths. The source checkout remained clean at ec9f989c829f74c23c8377cdc5b643dfde81ca6e. GPU validation at 2819966 was reused only after training/feedback-code identity checks.

Training dataset SHA256: 7880ce74988cbc49ba7bbda86d0973cd5a77a4a029730b33638be1eeac773878
Development dataset SHA256: 88031b20fff72f86a5ef7958cbf2761c039c4ba8fac8f20d5b1c97d2cf3d79d3

## Outcomes

| Quantity | Uniform | Joint |
|---|---:|---:|
| Baseline correct | 5/56 | 5/56 |
| First checkpoint correct | 5/56 | 6/56 |
| Second checkpoint correct | 2/56 | 4/56 |
| Final correct | 4/56 | 6/56 |
| Gain versus own baseline | -1.79 pp | +1.79 pp |
| Paired 95% interval for gain | [-10.71, +7.14] pp | [-7.14, +10.71] pp |
| Newly correct / newly incorrect vs baseline | 3 / 4 | 4 / 3 |
| Sampled and consumed training completion tokens | 132,142 | 122,223 |
| Training prompt tokens | 15,488 | 13,792 |
| Optimizer updates | 8 | 7 |
| Training completions | 128 | 112 |
| Correct training completions | 17 | 13 |
| Evaluation output tokens, all four evaluations | 292,404 | 293,808 |
| Arm elapsed time, training plus evaluation | 2h 54m 30s | 2h 48m 12s |

Joint uniquely solved three final development puzzles that uniform missed; uniform uniquely solved one. Exact paired sign/McNemar binomial p=0.625 (four discordant puzzles), also inconclusive. The independent bootstrap calculation convolves the empirical paired-score distribution exactly, avoiding Monte Carlo percentile noise. The original runner's 1,000-resample interval was [-1.79, +10.71] pp; both calculations include zero, and the original output is preserved. These puzzle-level intervals do not quantify variation across training seeds or correct for adaptive development-set reuse.

## Did the selector change training?

The first two selected configurations were identical: length 2 / alphabet 3 / no repeats, then length 3 / alphabet 3 / no repeats. In block three, uniform selected length 2 / alphabet 3 / repeats, while joint returned to length 2 / alphabet 3 / no repeats. Joint probabilities changed in response to measured gains; before the third selection, the favored configuration had probability 14.82%, versus 14.29% under uniform.

Thus the realized configuration sequences differed only in the last block. The first-checkpoint output difference preceded any effect of adaptive feedback on sampling and cannot be attributed to ACG. Full deterministic training was not enabled; the precise source of this early divergence has not been isolated. The pilot confirms implementation of the feedback mechanism, but does not isolate the benefit of multidimensional modeling versus independent attributes or a scalar difficulty rule.

## Cost and audit

Realized training-token mismatch was 7.51% of the larger total, exceeding the prespecified 5% tolerance. Uniform overshot its target by 12,142 tokens and joint by 2,223 because stopping occurs after complete optimizer updates. This is not an equal-training-token comparison. Arm elapsed times differed by 3.61%, but similar elapsed time does not imply equal training work; evaluation dominates runtime.

Slurm job 30192453 used 2,044 single-GPU seconds for validation; job 30195775 used 20,569 seconds for comparison. Total: 22,613 seconds = 6h 16m 53s, below the approved eight-hour ceiling by 1h 43m 07s. Both jobs completed with exit 0:0; no allocations remain for this experiment. The rejected dependent submission incurred no allocation. No replacement attempts were needed.

CPU re-audits independently verified 240 training rewards and 448 development scores across the two arms, raw-token accounting, training-pool draws, selector updates, adapter-file hashes, recorded Adam step continuation, and checkpoint state files. A separate local implementation rechecked all saved scores against the frozen answer keys, dataset hashes and cross-arm settings. Model/optimizer binaries remain on Bouchet and are intentionally excluded from the shareable bundle. There are no retained/excluded configuration arms in this experiment: all seven configurations remained eligible in both; per-configuration results are in independent-final-analysis.json.

## Next bounded experiment

Before spending on a larger efficacy comparison, run a short two-replicate replay of the identical first training block with deterministic execution where supported, identical fixed tasks and seeds, and no selector adaptation. Compare token streams, rewards, weight hashes and development scores. This would distinguish an implementation or RNG-state discrepancy from numerical execution variability. It would not test ACG efficacy. Size and approve that diagnostic budget before submitting; no new job was launched here.

After that check, preregister a joint-versus-uniform comparison with more feedback opportunities and a tighter realized-cost tolerance, then replicate over seeds if budget permits. Reserve independent evaluation data rather than using selector-feedback scores as confirmation. A joint-versus-independent-attribute baseline would be needed for a specific claim about interactions between difficulty dimensions. The current result neither proves nor disproves that claim, nor does it establish generalization to real dataset selection.
