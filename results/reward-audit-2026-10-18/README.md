# Sampled-reward audit and GRPO pilot artifacts, 18 October 2026

> **Scope:** this checksummed bundle covers the October 18 sampled-reward audit, prompt ablation and static uniform GRPO pilot. It does not contain the later adaptive comparison. See [project status](../../docs/status.md) and [the completed adaptive record](../../docs/joint-uniform-results-30195775.md).

See [the results and decision](../../docs/reward-audit-2026-10-18.md) and
[the frozen protocol](../../docs/reward-audit-protocol.md).

`artifacts.tar.gz` contains shareable artifacts under original repository-relative paths:

- Frozen `train`, `hard_dev`, and smoke-14 development inputs and the calibration manifest.
- All 64 audit and 320 training completions, token IDs, exact rewards, and advantages.
- Both prompt-ablation reports and the paired pre/post-training development reports.
- Run configurations, trainer state and metrics, token/memory accounting, independent
  checks, Slurm logs/accounting, source revisions, and exact analysis scripts.
- Cancelled/default-sampler and failed/cuDNN attempts, labeled as excluded.

`inventory.json` records every archived file's size and SHA-256 and the archive's
checksum. Each tar member was independently read and verified against the inventory.
The archive excludes weights, optimizer/RNG binaries, duplicate tokenizer files, and
bytecode. It contains no environment caches or credentials. The unchanged full dataset,
including unscored final-test inputs, is in the earlier
[calibration bundle](../calibration-2026-10-18/README.md).

Inspect or extract from a fresh repository checkout:

```bash
tar -tzf results/reward-audit-2026-10-18/artifacts.tar.gz
tar -xzf results/reward-audit-2026-10-18/artifacts.tar.gz
python runs/reward-audit-20261018/analyze.py
python runs/reward-audit-20261018/report.py
```

Install the project's development dependencies before analysis. The optional
`check_token_decodes.py` also requires `tokenizers` and access to the pinned Qwen
snapshot; adapt its Bouchet scratch path when running elsewhere. Use new output
paths for new GPU runs, following the protocol. Source commits are embedded in the
reports/run configurations; the accepted pilot ran clean source `e5685f5`.
The accepted audit used `fedcc52`; the independent ablation used `f25e125`.

The adapter and full optimizer checkpoint remain on Bouchet at
`runs/reward-audit-20261018/pilot/`. Adapter integrity is recorded in
`checkpoint-check.json`: SHA-256
`11924cddd4a09f8e2c62d1340baad5fc2f392043508779424928f31fe3c0858f`,
25,720,120 bytes. Its pinned base is Qwen/Qwen3-1.7B revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Model binaries are intentionally
kept outside Git, following the repository workflow.
