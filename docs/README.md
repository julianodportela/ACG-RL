# Documentation index

Start with the [project README](../README.md). Current guides were reviewed November 9, 2026,
against the integrated implementation (baseline `3fe73ba`) and this update's calibration runner.

## Current project guides

| Document | Role |
| --- | --- |
| [Status and evidence](status.md) | Implemented capabilities, experiment history, evidence availability and limits |
| [Joint curriculum research report](joint-curriculum-research-report.md) · [PDF](joint-curriculum-research-report.pdf) | What we built on the two research branches and which findings repeated on a second training seed |
| [Completed 42-cell grid experiments](../results/v2-completed-2026-11-28/README.md) | All 24 completed seed-0 runs, paired accuracy by token budget and replayable response records |
| [Fresh-puzzle transfer and checkpoint interventions](../results/v2-transfer-2026-11-28/README.md) | Independent-seed study, feedback interventions, direct mixed-group selector and production job ledger |
| [Method and experiment design](experiments.md) | Learning loop, selector, data policies and comparison rules |
| [Roadmap](roadmap.md) | Prioritized diagnostics and research milestones |
| [v2 experiment log, November 15](v2-experiments-2026-11-15.md) | The v2 pipeline, the 42 cell task space, every curriculum arm and model we ran, and results so far, with the [artifact bundle](../results/v2-2026-11-15/README.md) |
| [Experiment synthesis and proposed next phase](experiment-synthesis-2026-11-12.md) | Complete results through the frozen final test and recommended research direction |
| [Isolated experiment record](isolated-experiments-2026-11-10.md) | Consolidated diagnostic results, evidence limits and decisions |
| [Multi-configuration screen](screen-grid-v1.md) | Planned run: eight-cell task-space screen with cap probe (screen-v1) |
| [Benchmark v2](benchmark-v2.md) | Five-role structure-disjoint data freeze for the next comparison |
| [Truncation-masking ablation](mask-ablation-v1.md) | Phase 4a: plain vs capped-completion-masked GRPO on benchmark v2 |
| [Frozen final-test comparison](solver-final-test-v3.md) | Current run: pinned base versus selected update-50 adapter |
| [Solver pilot continuation](solver-pilot-extension.md) | Completed run: resume checkpoint 10 and train to update 50 |
| [Ordinary GRPO learning pilot v3](solver-pilot-v3.md) | Completed ten-update protocol and final-answer reward contract |
| [Ordinary GRPO pilot v2](solver-pilot-v2.md) | Completed paired prompt check and GPU preflight |
| [Calibration command](calibration.md) | Train-only sampled screen, no-clue controls and reserved confirmation |
| [Focused calibration follow-up](calibration-focused.md) | Protocol used by completed job 32720828 to repeat the selected region on old and fresh puzzles |
| [Model viability test matrix](model-viability-matrix.md) | Completed inference comparisons, original matrix design and diagnostic history |
| [Running the project](running.md) | Setup, controls, data preparation and entrypoint distinctions |
| [Contributing](../CONTRIBUTING.md) | Development and documentation conventions |

## Completed adaptive pilot records

| Document | Role |
| --- | --- |
| [Joint/uniform protocol](joint-vs-uniform-protocol.md) | Settings and acceptance rules for the completed historical pilot |
| [GPU validation, job 30192453](joint-gpu-validation-30192453.md) | Recorded two-block integration validation |
| [Completed results, job 30195775](joint-uniform-results-30195775.md) | Final recorded pair, costs, uncertainty and limitations |
| [Uniform first checkpoint](joint-uniform-first-checkpoint-30195775.md) | Superseded interim observation |
| [Joint first checkpoint](joint-first-checkpoint-30195775.md) | Superseded interim observation |

These newer records describe completed runs. Their raw run bundle is not committed alongside
the two older result archives. See [evidence availability](status.md#evidence-available-and-still-missing).

## Earlier experiment records and raw bundles

| Document | Role |
| --- | --- |
| [October 17 baseline](baseline-2026-10-17.md) | Original harder-grid evaluation |
| [October 18 calibration](calibration-2026-10-18.md) | Easier-grid calibration and saved-output audit |
| [October 18 reward audit/static pilot](reward-audit-2026-10-18.md) | Sampled reward signal and short static GRPO training |
| [Calibration bundle](../results/calibration-2026-10-18/README.md) | Checksummed raw calibration artifacts |
| [Reward-audit bundle](../results/reward-audit-2026-10-18/README.md) | Checksummed raw audit/static-pilot artifacts |

Historical scores use different checkpoints or execution settings. Read each record's
provenance before pairing reports.

## Historical plans

- [Post-baseline experiment roadmap](experiment-roadmap.md): earlier branching diagnostic plan.
- [Selective-training cluster handoff](next-experiments-cluster-handoff.md): earlier static
  full-space/active-five plan, not the joint/uniform experiment.
- [Reward-audit protocol](reward-audit-protocol.md): protocol for the October 18 audit/static pilot.

Historical plans and partial records are preserved to explain prior decisions. They do not
override the current status, roadmap, or the frozen protocol of an already completed run.
When a completed-run record contains proposed next work, use the current roadmap to see
whether that proposal remains outstanding.
