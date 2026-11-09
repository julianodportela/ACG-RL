# Joint ACG versus uniform: completed pilot protocol

**Status: completed historical operational pilot.** This page records the protocol for
GPU validation job 30192453 and comparison job 30195775. It is not a pending submission
or the current next-run plan. See [completed results](joint-uniform-results-30195775.md),
[current status](status.md) and [roadmap](roadmap.md).

## Research question and implementation

The pilot compared the repository's joint configuration selector with uniform configuration
selection while keeping the solver training setup fixed. Uniform means a trained GRPO solver,
not an untrained model. This was an operational one-seed screen, not a full effectiveness study.

The selector originated in commit `513de5a`. Its implementation SHA-256 was
`ac5b86e956a8531690349746e52ab676e6621d1ad55156cc6ed792c8c6c3ce5e`.
It maintains a value per complete configuration, initially zero:

```text
g = mean paired development accuracy after training minus before training
V[c] <- V[c] + 0.2 * (g - V[c])
p(c) = 0.9 * softmax(V / 0.1)[c] + 0.1 / K
```

Zero and negative gains are retained. Uniform keeps p(c) = 1/K. Solver GRPO rewards are
binary exact correctness; development gain updates the selector. The joint rule is a
small bandit prototype. It does not estimate counterfactual value for unselected configurations.

## Frozen comparison settings

| Item | Setting |
| --- | --- |
| Model | Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Solver training | LoRA + GRPO; rank 16, alpha 32, dropout zero; beta 0.04 |
| Microbatch / accumulation / generation batch | 4 / 4 / 16 completions |
| Learning rate / schedule | 1e-5 / constant |
| Sampling | Four completions per prompt, temperature 1.0, top-p 1.0, top-k/min-p disabled |
| Completion limit | 2,048 tokens |
| Prompt / thinking | Original prompt / disabled |
| Evaluation | Greedy, one worker, all 56 development puzzles |
| Training data | Fixed pool of 56 train puzzles, eight per each of seven legal configurations |
| Varying properties | Length, alphabet size and repetition |
| Fixed generator properties | Maximum clues six and overlap zero |
| Training / selector / pool seeds | 43 / 43 / 1043 |
| Target per arm | 120,000 actual sampled completion tokens |
| Feedback milestones | Absolute 40,000, 80,000 and 120,000 sampled tokens |
| Step ceiling | 12 optimizer updates per arm |
| Arm order | Uniform, then joint, each with fresh identical initialization |

Train SHA-256:
`7880ce74988cbc49ba7bbda86d0973cd5a77a4a029730b33638be1eeac773878`.

Development SHA-256:
`88031b20fff72f86a5ef7958cbf2761c039c4ba8fac8f20d5b1c97d2cf3d79d3`.

Within each arm, the same solver, optimizer, scheduler and training RNG persist across blocks.
Per-configuration pool streams match the nth visit's puzzle draws across arms. Each generation
batch has distinct prompt IDs; frozen training puzzles may recur between batches.

Fixed-pool reuse was an explicit change from fresh-only generation. The existing calibration
grid has no unused reachable puzzle IDs for one legal configuration under full benchmark-ID
exclusion. Fresh mode remains implemented and fails preflight on this grid; it was not silently
relaxed. Development and final-test examples are excluded from solver training.
Final-test manifests/IDs are validated, but final tests are not scored.

## GPU validation and run orchestration

The recorded validation used two optimizer/feedback blocks and a deterministic 14-puzzle
development subset: the two smallest canonical puzzle IDs per configuration. It ran baseline
and two feedback evaluations. That subset was only for integration validation; the accepted
comparison used the full 56-puzzle feedback set.

`run_joint_comparison.py` requires a passing audit before accepting validation or starting
the comparison. It can reuse validation only after training/feedback-code identity checks.
Audits check saved training/development scores, chosen configurations and pool draws, token
accounting, checkpoint hashes, optimizer step continuation and checkpoint state files.
CPU tests alone are not GPU validation.

Each comparison arm runs baseline plus three scheduled feedback evaluations. Uniform incurs
the same feedback schedule. The process stops on failure, timeout or insufficient time for
the second arm and preserves partial artifacts. The entrypoint does not resume interrupted runs.

The recorded validation source was `2819966f2f10faf8dff28a10ef5febc0a3765192`;
the comparison ran clean source `ec9f989c829f74c23c8377cdc5b643dfde81ca6e`.
The source-level mechanism is now included in main. The records describe successful
historical GPU audits; this documentation update did not rerun them or retrieve their raw bundle.

## Cost and acceptance rules

Stop only after complete optimizer updates; charge all generated completion tokens, including
wrong, invalid, capped and unused samples. Preserve four-sample groups and report actual
overshoot, updates, prompt tokens, optimizer consumption, feedback tokens and allocated GPU time.

The predeclared tolerance was 5% of the larger realized training-token total. A pair outside
that tolerance is cost-unmatched and cannot support an equal-training-token win claim.
The completed pilot was outside tolerance: 132,142 uniform versus 122,223 joint tokens,
a 7.51% mismatch. Actual per-arm update counts were eight and seven.

The recorded execution decision on October 21 used a round ceiling of eight allocated
single-GPU hours including validation/failures. It superseded the earlier preparation-only
six-hour planning text. The completed record reports 6h16m53s across both jobs.
These are historical bounds and accounting, not a budget or authorization for a future run.

## What this pilot can establish

The record demonstrates a reported end-to-end execution of the feedback mechanism and an
exploratory comparison. Joint finished at 6/56 and uniform at 4/56, both starting at 5/56.
Uncertainty includes zero. Development is adaptively reused, and one seed with three blocks
does not provide independent evidence of generalization or reliable superiority.

Only the last selected configuration differed between arms. First-checkpoint outputs diverged
before adaptation changed selection; the source of that execution variability remains unresolved.
A claim about joint modeling needs independent/scalar controls, and later efficacy work needs
more feedback opportunities, matched actual cost, repeated seeds and independent evaluation.
See [the current roadmap](roadmap.md) for the proposed sequence.
