# Juliano versus uniform: Mastermind operational pilot

Status: prepared, not submitted; no adaptive GPU validation yet. Let static job
30166064 finish unchanged. Its seven-versus-five result is a diagnostic of a fixed
training mixture, not a test of the adaptive method.

## What the repository actually implements

Juliano Portela introduced `src/acg_rl/selectors.py` in commit `513de5a`.
The selector implementation remains byte-for-byte unchanged in this branch.
Its SHA-256 is `ac5b86e956a8531690349746e52ab676e6621d1ad55156cc6ed792c8c6c3ce5e`.
The proposal and `docs/experiments.md` describe a configuration-selection loop:
choose a puzzle configuration, train the solver, measure development improvement,
and update the selector. The implemented joint selector is a small bandit prototype,
not a neural selector or a completed meta-RL algorithm.

For each complete configuration c, its value V[c] starts at zero. After a training
block, let g be mean paired development accuracy after minus before training.
Update only the selected configuration:

```
V[c] <- V[c] + 0.2 * (g - V[c])
p(c) = 0.9 * softmax(V / 0.1)[c] + 0.1 / K
```

Negative and zero gains count. Uniform sampling keeps p(c) = 1/K throughout.
The solver itself still trains with binary exact-answer GRPO rewards; development
gain is the selector's feedback, not the solver's reward. Sequential gains can be
noisy and depend on the current solver; they are not causal estimates of unchosen
configurations' value.

## The comparison

Both arms start from the same pinned Qwen3-1.7B checkpoint and train on the same
56 frozen training puzzles, eight in each of all seven legal configurations.
The only experimental difference is `--strategy joint` versus `--strategy uniform`.
No-Juliano means a solver trained with uniform selection, not an untrained model.
The uniform arm performs every development evaluation too, to match overhead.

Use the original prompt, four completions per prompt, 2048 completion cap,
constant learning rate, seed 43, selector seed 43, and training-pool seed 1043.
The plan pins the model revision and input checksums. Each arm has its own fresh
solver and optimizer; within an arm both persist across blocks. Per-configuration
random streams match the nth visit's puzzle draws across arms. Different selected
configurations and different sampled completions are expected consequences of
the intervention.

This fixed-pool protocol explicitly changes the original fresh-online generation
policy. Training puzzles may repeat across batches, but each four-prompt batch
has unique IDs. Development and test puzzles never enter training. All frozen
splits are validated, but final tests are never scored. The fresh-only mode remains
available and retains its exclusions; it fails preflight on the present tiny grid
because one configuration has no unused reachable puzzle IDs. Fixed-pool reuse
avoids that obstruction without removing hard configurations.

## Bounded first pilot and acceptance

The prepared pair targets 120,000 sampled completion tokens per arm, with feedback
at absolute 40,000, 80,000, and 120,000 token milestones and a maximum of 12 optimizer
steps. A complete arm therefore has three training blocks and four full development
evaluations, including baseline. Stop and evaluate only at optimizer boundaries;
charge all overshoot. The first two feedback updates can affect subsequent choices.
An arm hitting the step ceiling before the target is incomplete.

Before accepting a paired result, validate real GPU execution across multiple blocks:
solver/optimizer continuity, token journals, exact rewards, selected-configuration
attribution, checkpoint hashes, and development isolation. The saved selector states
must follow the formula; zero gain legitimately leaves probabilities unchanged.
CPU tests alone do not establish that the trainer integration works on a GPU.

Report actual training tokens, evaluation tokens, GPU type, runtime versions, and
allocated GPU time. Use the same execution settings for both arms. If actual training
token totals differ by more than 5% of the larger total, label the pair cost-unmatched
and make no matched-budget win claim. Do not tune settings or drop configurations
after seeing outcomes. Preserve failures and rerun affected comparisons if a protocol
correction is necessary. This entrypoint does not support resuming interrupted runs.

Full development evaluation is expensive on the current A5000: the static run took
about 28 minutes for the base checkpoint and 44 minutes for the trained checkpoint.
At similar speeds, this pilot could require roughly three GPU-hours per arm, including
training. That pair cannot be assumed to fit the remainder of the existing six-hour
ceiling. The plan does not authorize or submit new allocations. A later execution
decision must account for smoke validation, the current job's final cost, and an
explicit budget; no extra GPU jobs are queued by this preparation.

## What a result could establish

The first pair checks that the end-to-end prototype works and gives an exploratory
joint-versus-uniform comparison. Plot development accuracy against actual sampled
training tokens and report paired changes and uncertainty. Development data are
adaptively reused for selection, so these scores are feedback diagnostics, not an
independent generalization test. One seed and three blocks cannot establish reliable
method superiority. A negative or flat result is still informative about this pilot.

A later effectiveness study needs adequate training, multiple seeds and a separately
frozen evaluation design. A claim that joint modeling exploits configuration
interactions also needs independent/scalar controls: joint versus uniform alone
does not isolate that mechanism. The present grid varies length, symbol count and
repeats; clue count and overlap are fixed. Real dataset selection remains a later
application, after the Mastermind mechanism is demonstrated.
