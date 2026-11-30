# Prospective 8B mixed-group comparison

The completed comparison scored the direct selector at 495/576 on the fresh panel, against 535/576 for joint and 532/576 for uniform. The design below was recorded before the fresh endpoint finished. [Final scores and paired intervals](final/direct/results.md)

On November 28 we added a follow-up after the historical CPU replay and before any fresh 8B endpoint finished. Its results are reported separately from the original size interaction. The replay used 7,152 historical puzzle groups. Predicting the observed group event improved its Brier score in each of the four logs. These measurements assess prediction under the historical sampling policies. [Rollout replay](../v2-completed-2026-11-28/mixed-groups.md)

The new `mixed_lr` arm uses the existing pairwise logistic cell features, ridge penalty, decay, softmax temperature and uniform exploration floor. Its target is one binary observation per puzzle indicating whether the eight rollout samples contain both success and failure. Sampling favors cells with high predicted mixed probability. The historical Qwen3-8B adaptive policy supplied many mixed groups but trailed uniform on the original held-out tasks. This makes 8B a direct test of whether a more accurate forecast of gradient availability translates to improved solving.

- **Primary comparison.** Accuracy of `mixed_lr` minus `joint_lr` at 16,384 tokens on the 144 fresh in-grid puzzles, four samples per puzzle. Report the two raw numerators and the paired cell-stratified puzzle bootstrap interval.
- **Secondary comparisons.** Compare with uniform on the same fresh puzzles. Report both comparisons on the 240 extrapolation puzzles, the shorter token budgets, mixed-group rate, actual training tokens, optimizer updates and device-hours.
- **Matched training.** One additional 100M-token run shares the existing seed-1 controls, Qwen3-8B revision, H200 hardware class, trainer, run budget, decoding and feedback schedule. The primary endpoint and new arm were chosen using only the historical archive. One training seed limits the inference across retrainings.

Submit with `PYTHONPATH=src python scripts/v2_transfer_launch.py direct --submit`. The separate CPU collector is `PYTHONPATH=src python scripts/v2_transfer_launch.py collect-direct --submit`. Its reports and replayable archive go under `transfer-20261128/analysis-direct/` in the Bouchet v2 scratch directory. The live report command uses `scripts/v2_transfer_results.py --direct --out DIR`.
