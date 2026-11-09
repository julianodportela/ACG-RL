# Sampled reward audit and uniform GRPO pilot — 18 October 2026

> **Historical reward-audit and static-pilot record.** The decision below describes the October 18 evidence. The integrated adaptive controller and a later comparison were subsequently recorded; see [current status](status.md) and [completed adaptive results](joint-uniform-results-30195775.md). Preserve the original measurements and source revisions below.

The audit and training share a configurable completion budget (default 2,048), the actual TRL GRPO generation/scoring method, and explicit sampling settings. This session keeps the original training prompt and measures the formatting intervention separately. No curriculum comparison or final-test model scoring was run.

## Reward audit

Exactly eight training puzzles from each requested configuration, four samples per prompt: 16 groups and 64 completions. Pinned Qwen3-1.7B, seed 42, thinking disabled, temperature 1.0, top-p 1.0, top-k disabled, min-p disabled, repetition penalty 1.0, and a 2,048-token cap. Dropout is disabled in both audit and training.

| Configuration | Mixed | All wrong | All correct |
| --- | --- | --- | --- |
| Length 2, 3 symbols, repeats=True | 5/8 | 3/8 | 0/8 |
| Length 2, 4 symbols, repeats=False | 3/8 | 5/8 | 0/8 |

Total: **8/16 mixed groups**, 12/64 correct completions, 50/64 format-valid outputs, 4/64 cap hits, and 32 nonzero actual GRPO advantages. The predeclared pilot gate was at least three distinct prompts with mixed rewards; it passed.
The audit generated 71,262 completion tokens and consumed 7,568 prompt tokens. No optimizer update occurred. Peak allocated GPU memory was 7.24 GiB on RTX A5000.
All 64 scores, format checks, token-ID decodes, and grouped advantage calculations passed independent checks. All 12 successful trajectories took 292–1,372 tokens; none contained a correct scored answer within its first 256 tokens. These prefix checks are not a separate resampling experiment.

Uniform legal-code guesses would average 5.35 correct on the earlier 56-puzzle calibration and 6.22 correct on these 64 audit completions. Mixed rewards establish a relative training signal; they do not by themselves establish above-chance reasoning or successful learning.

## Independent prompt-format ablation

The same frozen 14 development puzzles were scored on one L40S allocation with greedy decoding and a 2,048-token cap. Only the formatting example changes; length-three prompts are unchanged.

| Prompt | Correct | Valid format | Wrong-length outputs | Cap hits | Output tokens |
| --- | --- | --- | --- | --- | --- |
| original | 1/14 | 10/14 | 1/14 | 2/14 | 15,704 |
| length-matched-v1 | 3/14 | 11/14 | 0/14 | 2/14 | 17,718 |

All six unchanged length-three control completions matched exactly. The two additional correct answers are an exploratory result on a small subset. The original-prompt L40S run differs from historical RTX A5000 outputs, so historical reports are not pooled as identical repeated trials. This ablation is separate from training; the pilot retains the original prompt.

## Static uniform GRPO pilot

Uniform sampling over all 56 frozen training puzzles (seven configurations), 20 optimizer steps, seed 42, and the original prompt. Four completions per prompt; 16-completion generation batches; training microbatch four and gradient accumulation four. LoRA rank 16, alpha 32, dropout zero, learning rate 1e-5, and beta 0.04. Sampling settings and the 2,048-token cap match the audit.

Completed 20 steps and 320 completions in 19.99 minutes. There were 29 mixed groups, 51 all-wrong groups, and 0 all-correct groups among 80 groups. Strict training reward was 36/320; it is diagnostic and is not a selector reward.
Actual sampled completion tokens: **363,606**. Optimizer-consumed completion tokens: **363,606**. Prompt tokens: 39,912. Incorrect, invalid, and capped generations remain included. The two completion totals coincide because this pilot consumes each rollout once; there is no global equal-token comparison stop.
All 20 losses and gradient norms were finite; all 20 steps had nonzero gradient norms. Every one of the 112 LoRA B tensors, initialized to zero, is now finite and nonzero. This checks parameter-update coverage despite the checkpoint warning retained in the raw log. All 320 reward/advantage records and token-ID decodes passed independent checks.
Peak PyTorch-allocated training GPU memory: **11.35 GiB** on H200. A separate nvidia-smi observation reported 25,361 MiB device memory used; it includes reserved/context memory and has a different scope. Driver: 580.178.04; CUDA: 13.0.
The saved adapter records the pinned base revision and its evaluator passes/verifies that revision explicitly. Base and adapter vocabularies, chat templates, and all 56 development prompt-tokenization checks agree.

### Paired development evaluation

Both evaluations use the same 56 development puzzles, original prompt, greedy decoding, 2,048-token cap, H200 allocation, and disabled cuDNN SDPA. The earlier 5/56 calibration is not the pre-training score for this comparison.

| Checkpoint | Correct | Accuracy | Wilson 95% CI | Valid format | Cap hits | Output tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 3/56 | 5.4% | 1.8%–14.6% | 38/56 | 17/56 | 72,157 |
| Adapter after 20 steps | 4/56 | 7.1% | 2.8%–17.0% | 31/56 | 22/56 | 81,081 |

Paired gain: **+1.79 percentage points**; paired-bootstrap 95% interval **-7.14 to +10.71 points**. 4 puzzles improved and 3 regressed. Gain per 1,000 optimizer-consumed completion tokens: 0.00004911.
This is one small, single-seed pilot. It does not establish reproducible learning or curriculum effectiveness. Before a main curriculum comparison, repeat a promising solver pilot and validate development-gain sensitivity under matched training blocks.

**Decision:** defer curriculum comparisons. Mixed rewards and parameter updates are verified, but a net gain of one puzzle with a wide interval does not establish reliable solver learning. Valid-format outputs fell from 38 to 31 and cap hits rose from 17 to 22. Continue bounded solver validation: an unchanged-checkpoint control, replication with another training seed, and matched training-block tests of development-signal sensitivity. No new large run is implied by this result.

## Runtime cost

The paired development evaluations generated 153,238 completion tokens (14,104 prompt tokens) and took 44.03 minutes. Evaluation cost is separate from the 363,606 training completion tokens.
All five Slurm allocations used one GPU each: 5,531 allocated GPU-seconds, or 1.5364 GPU-hours, including failed/cancelled overhead. GPU types differ, so this is allocation accounting rather than equivalent hardware cost. Successful pilot job 29988521 completed with exit code 0 and released its allocation.

## Reproduction, provenance, and excluded attempts

Model revision: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Accepted audit: job `29987135`, source `fedcc52`, RTX A5000. Prompt ablation: job `29986680`, L40S. Successful pilot allocation: job `29988521`, source `e5685f5`, H200. The source tree was clean during accepted run initialization and recorded evaluations.
The first audit attempt (`29986679`) was cancelled and excluded when Transformers replaced requested temperature 1.0/top-p 1.0 with Qwen defaults 0.6/0.95. The shared implementation now aligns model and trainer generation configurations and records/checks the effective settings.
The first pilot allocation (`29987919`) failed in cuDNN SDPA during base evaluation, before training. The retry disables that backend consistently for base evaluation, training, and adapter evaluation. Earlier audit/ablation reports keep their recorded execution protocol. Paired learning-value checks reject backend and prompt-version mismatches.
CPU validation: Ruff lint/format, shell syntax, and 44 tests passed. Runtime records include package versions, dataset hashes, task IDs, prompts, raw completions/token IDs, rewards, advantages, token costs, GPU memory, source revisions, and logs.
Adapter SHA-256: `11924cddd4a09f8e2c62d1340baad5fc2f392043508779424928f31fe3c0858f`. Weights and full optimizer checkpoints remain in `runs/reward-audit-20261018/pilot/`; the results archive preserves reports, logs, metadata, and a checkpoint integrity record without committing model binaries.
Run commands and the predeclared gate are in [the protocol](reward-audit-protocol.md). Complete shareable artifacts are in [the results bundle](../results/reward-audit-2026-10-18/README.md). Final-test datasets were never used for model scoring.
