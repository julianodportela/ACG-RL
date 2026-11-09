# Bouchet calibration — 18 October 2026

> **Historical calibration record.** The next-step decisions below describe this stage, before the reward audit and adaptive pilot. This run's 5/56 score is not interchangeable with other hardware/protocol baselines. See [current status](status.md) and [roadmap](roadmap.md).

The complete session artifacts are preserved in the
[results archive](../results/calibration-2026-10-18/README.md), with a SHA-256
inventory covering datasets, reports, raw completions, logs, and run scripts.

Source: `29ffd8983f78a873c2b93860a8d271e333f8fdcb` (latest pushed main checked over GitHub SSH).
Unmodified model/evaluator, pinned Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, greedy decoding, thinking disabled, seed 42.

## Baseline audit

Recomputed all 112 saved scores and format checks; report and dataset hashes match the published baseline. Forty format-valid wrong outputs, 68 cap-hit outputs without valid answers, four finished-invalid outputs, and two cap-hit outputs containing an answer opening tag. Categories can overlap.
Retained three complete examples per available main category and inspected their rules, reasoning, and endings (only two answer-at-cap examples exist). Sampled format-valid wrong answers violate clues. Finished-invalid examples include wrong-length answers. The prompt constructs rules/clues without accessing the solution; no scorer mismatch found.

## Calibration

The versioned grid generated 56 training, 56 development, 56 ID-test, and eight OOD-test puzzles. Final-test splits were not evaluated. Oracle: 56/56; invalid control: 0/56.
Realized development clue counts range from one to three. Configuration diagnostics and complete selected failures are retained beside the reports.

| Run | Correct | Wilson 95% CI | Valid format | At cap | Output tokens | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| smoke14-2048 | 1/14 | 1.3%–31.5% | 6/14 | 6/14 | 18339 | 293.1 |
| dev56-2048 | 5/56 | 3.9%–19.3% | 27/56 | 23/56 | 77374 | 1203.8 |

### Full-development slices

| Length | Symbols | Repeats | Correct | Wilson 95% CI | Valid | At cap |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 3 | False | 0/8 | 0.0%–32.4% | 4/8 | 1/8 |
| 2 | 3 | True | 2/8 | 7.1%–59.1% | 6/8 | 2/8 |
| 2 | 4 | False | 2/8 | 7.1%–59.1% | 3/8 | 4/8 |
| 2 | 4 | True | 0/8 | 0.0%–32.4% | 5/8 | 2/8 |
| 3 | 3 | False | 1/8 | 2.2%–47.1% | 6/8 | 1/8 |
| 3 | 3 | True | 0/8 | 0.0%–32.4% | 2/8 | 6/8 |
| 3 | 4 | False | 0/8 | 0.0%–32.4% | 1/8 | 7/8 |

The full run repeated the 14 smoke prompts: 14/14 completions and 14/14 strict scores matched. These are repeated greedy measurements, not independent trials.

## Concurrency

Two trials per worker count, eight fixed development prompts, 128-token limit; exact output equality checked against serial execution.

| Workers | Median output tokens/s |
| --- | --- |
| 1 | 46.26 |
| 2 | 59.08 |
| 3 | 62.56 |
| 4 | 64.76 |

These short-probe rates are separate from full-budget evaluation throughput.

## Decision

Proceed next to sampled-rollout audit implementation; no training launched.
Selected concurrency: 4 workers.

## Runtime and reproducibility

Job `29982027` used an RTX A5000. The preceding L40S startup job `29981883` failed an assertion before inference (35 seconds); its original assertion did not identify whether revision or placement failed. The diagnostic retry verified both.
Slurm confirms job `29982027` completed with exit code 0 in 27 minutes 56 seconds. Including the failed startup, allocated GPU time was 0.4753 GPU-hours. All calibration report IDs, scores, format checks, token totals, completion journals, and hashes passed the final integrity audit. The allocation ended normally.
The regular-partition job was bounded to one hour. Adding the development partition was rejected by Slurm accounting/QOS. The batch job exits when its planned evaluations finish.
Reports include model revision, dataset hash, decoding settings, source revision/dirty status, hardware, package versions, wall time, tokens, and shared GPU-memory high-water mark. The ignored driver and batch files are retained with SHA-256 hashes in `provenance.json`; core inference source was unchanged.
Artifacts: `runs/calibration-20261018/`; dataset: `data/calibration-v1/`. No training or final-test model scoring was performed. Eight examples per configuration remain an exploratory screen, not a precise difficulty estimate.

The smoke success was `0 1 2`, identical to the literal prompt example. Its reasoning incorrectly accepted multiple candidate codes. It receives full strict-verifier credit, but this single success does not establish reliable constraint reasoning. Answer-frequency diagnostics in `summary.json` quantify this potential prompt-copying confound.

For the next reward audit, prioritize the two length-two configurations with 2/8 successes: three symbols with repeats, and four symbols without repeats. Each remains highly uncertain (Wilson 95% interval 7.1%–59.1%). Greedy success does not establish mixed sampled reward groups; implement and inspect that audit before GRPO. A length-matched prompt example is a justified separate calibration ablation, given the five wrong-length tagged outputs in the full run.

Full development dataset SHA-256: `88031b20fff72f86a5ef7958cbf2761c039c4ba8fac8f20d5b1c97d2cf3d79d3`.
Full development report SHA-256: `96f46dfd798d6dbff8cbfda1f69473c670077bff8a33d8153ab6d8d51071272f`.
