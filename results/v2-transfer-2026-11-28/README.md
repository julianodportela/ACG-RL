# Transfer and learning progress on Mastermind

## Completed study

The November 30 team report covers both research branches, the independent training seed, the 8B selector comparison and both rounds of checkpoint interventions. Its companion archives contain every planned endpoint. You can reproduce the comparisons on a CPU from a clean checkout. [Team research report](../../docs/joint-curriculum-research-report.md) · [PDF](../../docs/joint-curriculum-research-report.pdf)

| Results | Scored data | Replay archive and checksums |
| --- | --- | --- |
| [Main comparisons and interventions](final/primary/results.md) | [JSON](final/primary/results.json) | [Archive](final/primary/artifacts.tar.gz) · [SHA-256 inventory](final/primary/inventory.json) |
| [Direct 8B selector and its controls](final/direct/results.md) | [JSON](final/direct/results.json) | [Archive](final/direct/artifacts.tar.gz) · [SHA-256 inventory](final/direct/inventory.json) |

To replay the main comparison, run the following from the repository root. The analysis extra supplies NumPy. For the selector comparison, extract the direct archive in a fresh directory and add `--direct` to the Python command.

```bash
uv sync --locked --extra analysis
report_tmp=$(mktemp -d)
tar -xzf results/v2-transfer-2026-11-28/final/primary/artifacts.tar.gz -C "$report_tmp"
mkdir "$report_tmp/replay"
cp "$report_tmp/study/accounting.tsv" "$report_tmp/replay/"
PYTHONPATH=src uv run --no-sync python scripts/v2_transfer_results.py --require-complete \
  --panels "$report_tmp/study/panels" --runs "$report_tmp/study/runs" --out "$report_tmp/replay"
```

## Fresh-puzzle results for the four saved policies

At the prespecified 16,384-token endpoint, joint logistic selection raised 14B accuracy by 1.91 percentage points and lowered 8B accuracy by 3.30 points relative to uniform training. The 14B minus 8B difference was **+5.21 points** with a paired 95% puzzle-bootstrap interval of **+1.91 to +8.85**. These four seed-0 policies also produced the +8.51-point difference on the original held-out panel. All 144 fresh puzzles have new IDs. The two panels measure generalization across puzzles for the same learned weights. [Historical results](../v2-completed-2026-11-28/README.md) · [Fresh response records and paired intervals](fresh-saved/README.md)

| Model | Untrained base correct / 576 | Uniform correct / 576 | Adaptive correct / 576 | Adaptive minus uniform, points [95% interval] |
|---|---:|---:|---:|---:|
| Qwen3-8B | 504 | 543 | 524 | −3.30 [−5.90, −0.69] |
| Qwen3-14B | 522 | 559 | 570 | +1.91 [+0.52, +3.47] |

All four trained policies improved on their own base model under the same decoding protocol. At 8B, uniform training gained +6.77 [+3.65, +10.07] points over base and adaptive training gained +3.47 [+0.69, +6.42]. At 14B the corresponding gains were +6.42 [+3.99, +9.20] and +8.33 [+5.56, +11.46]. [Full comparison including both base models](saved-transfer/results.md)

![Paired effects on fresh puzzles. Adaptive training improves 14B accuracy and lowers 8B accuracy at every measured answer budget.](fresh-saved/budget-effects.png)

Bars show pointwise 95% intervals from 4,000 paired, cell-stratified puzzle resamples. On the 109 puzzles whose structure was absent from all four training histories, the primary interaction was +4.95 [+1.62, +8.45] points. On all 144 puzzles, resampling the 129 distinct structures together with their member puzzles gave +5.21 [+1.77, +8.85]. [Vector figure](fresh-saved/budget-effects.pdf) · [Fixed structural subset](structure-overlap.md)

At 16,384 tokens the four policies differed by 30 net correct responses in the interaction. The change in responses capped without a parseable answer accounted for 29, and the change in parseable wrong answers accounted for one. Extending the same generations to 24,576 tokens used another 341,941 tokens. Of the 83 responses capped without an answer at 16,384, 16 became correct, 56 ended wrong and 11 were still capped. The interaction at 24,576 was +4.17 [+1.04, +7.47] points. The paired change between budgets was −1.04 [−2.60, +0.35] points. [Per-policy outcomes](fresh-saved/README.md)

To regenerate the figure from the compact scored rows, run `PYTHONPATH=src python scripts/v2_saved_readout.py --require-complete` and then `python scripts/v2_figures.py --fresh results/v2-transfer-2026-11-28/fresh-saved`.

## Transfer outside the training grid

The secondary panel contains 240 previously defined puzzles in ten combinations with lengths or alphabet sizes outside historical training. At 16,384 tokens, adaptive selection scored 918/960 at 14B versus 876/960 for uniform, a gain of +4.38 [+2.19, +6.56] points. At 8B the counts were 810/960 versus 813/960, a difference of −0.31 [−3.12, +2.40]. The size interaction was +4.69 [+1.25, +8.54] points. At 24,576 tokens the extrapolation interaction was +1.25 [−1.98, +4.69] points. The corresponding fresh-puzzle interaction at that longer budget remained +4.17 [+1.04, +7.47]. The two panels support different conclusions about how far the size effect persists as the answer budget grows.

The untrained bases scored 746/960 at 8B and 830/960 at 14B on extrapolation. Both trained 8B policies gained over six points relative to base. At 14B the gains over base were +4.79 [+2.29, +7.40] points with uniform training and +9.17 [+6.77, +11.56] with adaptive training. Across both panels the six policies generated 69,019,900 tokens in 9,216 responses. All 9,216 terminal outcomes were verified from their original text. The archive contains the compact scored rows for both panels, model and decoding metadata, source chunk digests and completed H100 job accounting. [Scored results](saved-transfer/results.md) · [Replayable archive](saved-transfer/artifacts.tar.gz) · [Checksums](saved-transfer/inventory.json)

## Independent training seed at the 50M development milestone

On the same 48 development puzzles at 12,288 tokens, 8B uniform produced 77 correct answers in 96 responses after 50,028,253 sampled training tokens. The adaptive arm produced 80/96 after 50,846,492 tokens. The paired difference was +3.125 points [−4.17, +10.42]. The interval spans gains and losses. Both policies continue to the 100M training endpoint and a separate frozen test panel. [Puzzle-level counts, source hashes and paired estimate](feedback-50m.json)

## Prospective design

The historical seed-0 screen selected the 8B and 14B comparison. We fix the following analyses before generating responses on the new panels. Every uniform and adaptive result enters the report.

- The primary endpoint is mean single-response accuracy at 16,384 generated tokens on 144 fresh puzzles in the six held-out combinations, weighted equally across cells. Within each model subtract uniform from joint logistic selection. The primary comparison is the 14B difference minus the 8B difference. Use the same sampled puzzle indices across all four policies in the cell-stratified paired bootstrap (4,000 draws, seed 0). Report both component effects. The intervals condition on the trained policies and six cells.
- Secondary endpoints are accuracy on the ten previously defined extrapolation cells, per-cell effects, prefix accuracy at 8,192 and 12,288 tokens, and the full 24,576-token result for saved adapters and bases. Score actual token prefixes. Count correct, parseable wrong, capped without an answer, and invalid responses separately. A parseable answer can be scored even at a length cutoff. Use four responses per puzzle and the fixed Qwen3 sampling protocol. Run all saved policies and their bases at the same maximum length within a panel.
- Repeat both policies at 8B and 14B on one independent, matched training seed (1) at learning rate 5e-5 and a 100M sampled-token target. Use H200 GPUs. Measure feedback at 50M, then evaluate all 384 test puzzles at the primary 16,384-token cap. Report the actual delivered budget, number of updates, optimization and generation time, evaluation work and hardware. Seed 0 is discovery. One fresh training seed provides one replication.
- For a randomized checkpoint intervention, fork the saved Qwen3-1.7B uniform adapter and AdamW state. Its 36 training cells span the full success range. Define easy cells by parent accuracy at 12,288 tokens of at least .80, frontier cells by .35 to .65 inclusive and hard cells by at most .20. Sample uniformly within each stratum. Use all three interventions in each of two matched stochastic blocks, seeds 11 and 29, in seeded randomized submission order. Each child targets 8M additional rollout tokens and completes its last puzzle group. The common pre-intervention and six post-intervention evaluations use 72 distinct feedback puzzles, four samples each at 16,384 tokens. Primary mechanism endpoint is change in equally weighted feedback accuracy per million actual sampled tokens. Report the frontier advantage over the mean of easy and hard within each block and the individual stratum results. These two blocks characterize one starting checkpoint. Report the parent evaluation cost once and each child's evaluation cost separately.
- Training excludes the original evaluation set and both new panels globally by puzzle ID. Generating fresh puzzles also excludes every available historical training rollout ID. Feedback and final test panels are disjoint. The extrapolation panel has previously been inspected on other models. The mechanism study uses only development scores.
- Use the measured intervention gains to decide whether an online learning-progress selector merits a larger comparison. All training and evaluation jobs above are production measurements. They run independently of the sign of earlier outcomes.

The frozen panels, exact parent hashes, training cell assignments, and job order are in [the design manifest](panels/design.json). The historical seed-0 evidence is a separate analysis. The design and statistical workflow used the experimental-design and statistical-analysis procedures in [Kassis et al., Scientific Agent Skills (2026)](https://arxiv.org/abs/2609.00065).

The [fresh-panel readout](fresh-saved/README.md) reports a saved policy as soon as all 576 primary-panel responses are available. It includes each scored row and the eventual answer for responses that reached 16,384 tokens without a parseable answer. When both H100 jobs finish, an unattended CPU job verifies the four-policy result and writes it to `runs/transfer-20261128/fresh-saved/` on the shared project filesystem.

## Running on Bouchet

The frozen panels are part of the repository. For a fresh reconstruction from the historical rollout records, run `PYTHONPATH=src python scripts/v2_transfer_design.py`. The command checks the existing panel bytes and parent hashes. The production launcher takes one phase at a time and records Slurm job IDs in the existing v2 jobs ledger.

```bash
export PYTHONPATH=src
python scripts/v2_transfer_launch.py saved --submit
python scripts/v2_transfer_launch.py replicate --submit
python scripts/v2_transfer_launch.py blocks --submit
python scripts/v2_transfer_launch.py collect --submit
```

The collector starts after the 13 GPU jobs terminate. It validates the raw responses for each completed endpoint, preserves pending or unsuccessful endpoints in the report, and records scheduler accounting. It writes `results.md`, `results.json` and a compact replayable archive to `/nfs/roberts/scratch/pi_jks79/yd456/acg-v2/transfer-20261128/analysis/`. For an interim report use `PYTHONPATH=src python scripts/v2_transfer_results.py --out /tmp/acg-transfer-report`. To reproduce an archived report, extract its archive and pass `--runs study/runs --panels study/panels` to that command.

The matched replication uses explicit per-prompt rollout seeds to make a resumed update reproducible. The historical trainer used an engine-level training seed. Current within-seed comparisons share identical generation logic. Resume restores the policy, AdamW, selector and puzzle stream and discards speculative log suffixes at the last committed checkpoint. The 8M interventions finish the last complete puzzle group, bounding overshoot below 98,304 tokens. The replication preserves the original full-update stopping rule.

A subsequent [8B mixed-group comparison](mixed-comparison.md) uses the same uniform and joint controls and one additional production arm. Its analysis and collector have their own output directory.

The [submission ledger](submissions.json) records the production jobs and their code revisions. Once both collectors finish, the preservation job checks their report and archive hashes and writes the compact evidence to the shared project checkout under `runs/transfer-20261128/primary/` and `runs/transfer-20261128/direct/`. These directories also hold interim reports while the GPUs are working.

Full evaluation response chunks, raw training journals and loadable final adapters are separately preserved under `runs/transfer-20261128/raw/` on the shared project filesystem. Its inventory records individual file sizes and SHA-256 digests. An interim copy contains committed evaluation chunks. The final copy runs after the production collectors.

An inspection of the first committed child checkpoints verified all 392 AdamW parameter step counters in each of the six children against the parent and its new training ledger. The [optimizer continuity record](optimizer-continuity.json) gives the exact sampled-token and update counts at inspection.

Two CPU reports are produced as soon as the corresponding GPU measurements terminate. They appear under `runs/transfer-20261128/checkpoint-interventions/` and `runs/transfer-20261128/saved-adapters/`, so the independent-seed training runs can continue while those results are available.

The full-panel report checks every terminal answer against the original text and verifies each model identity. It computes paired curriculum and trained-versus-base effects on all 384 puzzles. After both H100 workers finish, the full report, scheduler accounting and replayable archive are written to `runs/transfer-20261128/full-saved/` on the shared project filesystem.

```bash
export PYTHONPATH=src
python scripts/v2_saved_readout.py --full-transfer --runs RAW_RUNS --out VERIFIED_RUNS --require-complete
python scripts/v2_transfer_results.py --saved-only --runs VERIFIED_RUNS --out REPORT_DIR --archive
```

## Structural transfer sensitivity

After generation began and before any complete fresh-policy evaluation was available, we checked all symbol and position relabelings against the archived training puzzle IDs. Of 144 fresh held-out puzzles, 35 have an equivalent puzzle in at least one of the four saved policies' training histories. The primary comparison uses all 144. A supplementary comparison uses the same 109 structurally unexposed puzzles for all four policies, maintaining equal weight for each of the six cells. Its CPU report is written to `runs/transfer-20261128/structural-sensitivity/` after the saved-adapter evaluations. The corresponding historical analysis retained 117 of 144 original held-out puzzles. Its 14B minus 8B difference was +8.85 percentage points, with a paired 95% interval of +4.81 to +13.04. [Orbit audit, historical results and fixed inclusion lists](structure-overlap.md)
