# Sampled reward audit and separate prompt-format ablation

> **Historical protocol for the October 18 reward audit and static GRPO pilot.** The accompanying [result record](reward-audit-2026-10-18.md) documents that experiment. Keep its frozen settings separate from the later [adaptive pilot protocol](joint-vs-uniform-protocol.md). Current capabilities and next work are in [status](status.md) and [roadmap](roadmap.md).

The 5/56 greedy calibration score is not evidence of above-chance reasoning:
uniform guesses over each puzzle's legal codes average about 5.35/56 on this grid.
Correct answers may also accompany faulty reasoning. The immediate question is
whether the intended GRPO sampler produces a relative binary reward signal.

## Frozen audit protocol

Use the existing calibration training split, seed 42, original prompts, disabled
thinking, and the pinned Qwen3-1.7B snapshot. Select all eight training puzzles from
each of `(length=2, symbols=3, repeats=True)` and
`(length=2, symbols=4, repeats=False)`, both with clue budget six and overlap zero.
No development or final-test prompts enter the rollout audit.

Generate four completions for each prompt (16 groups, 64 completions). Both audit
and pilot share `acg_rl.training.build_trainer`, TRL's actual
`_generate_and_score_completions`, and explicit settings: 2,048 completion tokens,
temperature 1.0, top-p 1.0, disabled top-k/min-p filtering, repetition penalty 1.0.
Four prompt groups form each 16-completion generation batch. No optimizer update
occurs in the audit.

Dropout is explicitly disabled for both audit and pilot (including LoRA dropout,
previously 0.05). Gradient checkpointing is temporarily disabled only during
generation to permit the KV cache, then restored for optimizer forwards. These
changes are recorded in run metadata. The model, prompts, cap, and sampling
settings remain identical between audit and pilot.

The model's generation defaults are explicitly aligned with TRL's configuration,
and the effective Transformers configuration is checked and recorded. This avoids
Transformers 4.57 silently replacing temperature 1.0/top-p 1.0 with Qwen's saved
defaults of 0.6/0.95. The initial live audit exposed this mismatch and was cancelled;
its artifacts are retained separately and excluded from the audit decision.

Record rendered prompts, task IDs/configurations, targets, every completion and
its token IDs, exact reward, format validity, EOS presence, cap hits, and actual
GRPO advantages. Token totals include invalid and incorrect generations and EOS,
excluding padding after EOS. Report all-wrong, all-correct, and mixed groups,
including configuration slices. Training separately records optimizer-consumed
prompt/completion tokens and all sampler costs; it does not enforce a global
equal-token comparison budget.

Before observing outcomes, define the pilot gate as **at least three distinct
prompts with mixed binary rewards**. This operational screen interprets "several
prompts"; it is not a significance test or proof of learnability. Verify recorded
advantages against the exact reward groups. If the gate fails, stop before GRPO
and diagnose the task/protocol. If it passes, complete the independent prompt
ablation, then run the bounded 20-step static uniform pilot on the full training
split. Retain the original prompt for this pilot so prompt changes do not confound
solver learning. Compare frozen development accuracy before/after at the same
2,048-token greedy protocol, plus reward, advantage, loss, gradients, memory,
and token use. No final-test model scoring is performed.
The adapter configuration records the pinned base revision, and the pilot's
adapter evaluator passes that revision explicitly and verifies the resolved hash.
This avoids silently loading a newer base checkpoint through adapter auto-loading.
The first H200 pilot allocation failed in cuDNN SDPA during the initial evaluation,
before training. The retry disables cuDNN SDPA for base evaluation, training, and
adapter evaluation, retaining PyTorch's other SDPA implementations. Reports record
this backend choice and paired learning-value checks reject mismatches. The earlier
audit and independent ablation retain their original recorded execution protocol.

## Independent prompt-format comparison

On the same frozen 14-puzzle development smoke subset, compare `original` against
`length-matched-v1` with greedy decoding at 2,048 tokens. Only the formatting
example changes: length-two prompts display `0 1`; the length-three prompts are
unchanged and serve as a consistency control. The variant never reads the answer.
Report accuracy, format validity, wrong-length tagged answers, and cap hits.
This comparison is not learning value and does not change training prompts.

## Commands

```bash
python scripts/audit_rollouts.py --data data/calibration-v1/train.jsonl \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --max-completion-length 2048 --out runs/reward-audit-20261018/audit
python scripts/prompt_ablation.py --data data/calibration-v1/hard_dev-smoke14.jsonl \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --out runs/reward-audit-20261018/ablation
```

On Bouchet, submit `scripts/reward_audit_bouchet.sbatch audit` and the separate
`ablation` mode. Both install the same locked training extras. Submit `pilot` only
after inspecting those results; its entry check also requires the saved gate
and both ablation reports. All commands require fresh output directories.
No new concurrency benchmark is needed; the greedy ablation uses four workers.
