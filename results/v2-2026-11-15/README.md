# v2 experiment artifacts, November 15, 2026

This bundle is a snapshot of the v2 curriculum experiments taken on the evening of November 15, 2026. It includes the finished Qwen3-1.7B comparison, but several runs were still training when it was made, so treat it as a progress snapshot rather than a final record. The write-up that explains the setup and every number is in [the v2 experiment log](../../docs/v2-experiments-2026-11-15.md).

`artifacts.tar.gz` holds everything needed to rerun the analyses without a GPU. Inside it, everything sits under a top level `v2` folder.

- `v2/space` has the frozen evaluation set (`eval_v1`, 42 cells with 24 puzzles each) and the extrapolation set (`extrap_v1`, 10 cells outside the training grid), each with its metadata.
- `v2/runs` has one folder per run and per base model screen. Each holds the run config, the per step training log, the Slurm and plan logs, the git commit and diff of the code each job ran (`provenance`), the summary and metadata of every evaluation, and two compact tables. `rollout_outcomes.jsonl.gz` lists every training completion with its step, cell, puzzle, reward, outcome and length. `eval/<name>/rows.jsonl.gz` lists every evaluation sample with its correctness, outcome, length and correctness when cut off at 4k, 8k and 12k tokens. Neither table includes the completion text.
- `v2/analysis` has the text and JSON outputs behind the tables in the write-up, namely the run report, the landscape tests for each screen, the curriculum simulations, the one step ahead prediction replays and the paired in training evaluation comparisons.
- `v2/report.json` is the machine readable run report and `v2/jobs.tsv` is the log of every Slurm submission.

The archive leaves out the LoRA checkpoints, the final adapters and the full completion texts, which add up to several gigabytes. They stay on the cluster scratch space under `/nfs/roberts/scratch/pi_jks79/yd456/acg-v2/runs`.

`inventory.json` records the size and SHA-256 of every archived file, the checksum of the archive itself and the source revision the bundle was built from. The `figures` folder has the PNG figures, one set per model, showing the difficulty landscape of each screen, the training dynamics (informative groups, gradient tokens, reward), where each curriculum spent its samples, and the in training evaluation curves.

You can list or extract the archive from the repository root like this.

```bash
tar -tzf results/v2-2026-11-15/artifacts.tar.gz
tar -xzf results/v2-2026-11-15/artifacts.tar.gz
```

The bundle can be rebuilt from the cluster with `scripts/v2_export.py`, which is how it was made. Rebuilding later will include whatever runs have finished by then.
