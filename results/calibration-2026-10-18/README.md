# Bouchet calibration artifacts, 18 October 2026

> **Scope:** this checksummed bundle covers the October 18 calibration session. It does not contain the later adaptive joint-versus-uniform run artifacts. See [project status](../../docs/status.md) and [the documentation index](../../docs/README.md) for the full experiment history.

See [the results summary](../../docs/calibration-2026-10-18.md) for the protocol,
configuration breakdown, uncertainty, concurrency measurements, and next step.

`artifacts.tar.gz` contains the complete session artifacts under their original
repository-relative paths:

- `data/calibration-v1/`: frozen datasets, generation manifest, and smoke subset.
- `runs/calibration-20261018/`: raw completions, evaluation reports, controls,
  selected examples, integrity audits, summaries, throughput measurements,
  runtime/provenance records, both Slurm logs, and the exact run/analysis scripts.

The archive excludes Python bytecode. It contains no model weights or environment
caches. `inventory.json` records each archived file's size and SHA-256, plus the
archive checksum. Every archived file was checked against its inventory entry.

Inspect or extract from the repository root:

```bash
tar -tzf results/calibration-2026-10-18/artifacts.tar.gz
tar -xzf results/calibration-2026-10-18/artifacts.tar.gz
```

Extraction restores the recorded paths; use a fresh checkout to avoid replacing
local artifacts. The retained scripts record the original Bouchet workspace and
output paths. Adapt those paths and choose fresh output directories for a new run.

Inference used clean source revision
`29ffd8983f78a873c2b93860a8d271e333f8fdcb`, pinned Qwen3-1.7B, greedy decoding,
thinking disabled, and seed 42. The successful GPU job was `29982027`; Slurm
confirmed completion with exit code 0. Calibration scored only development data;
the archived final-test datasets have no model evaluation reports.
