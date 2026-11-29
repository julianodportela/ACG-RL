# Project roadmap

Updated November 15, 2026. [Status](status.md) records what exists and the evidence behind it.
This page lists the next work; it does not record newly completed experiments.

## 1. Establish a useful task and generation protocol

First calibrate the task and generation protocol so the solver succeeds often enough to
provide a learning signal while still making mistakes. Aim for approximately 50% exact
correctness across repeated completions of representative puzzles in a configuration.
This is a practical target, not an RL eligibility requirement. Mixed within-prompt
rewards can support a bounded learning test below 50%; a strong solver need not be
made worse to hit this target.

The [calibration command](calibration.md) implements the initial train-only screen,
no-clue control and reserved confirmation using the shared GRPO sampler. Job 32713133
completed and its archived outputs were independently checked: the selected region scored
43.75% on screening but 12.5% on reserved puzzles. The
[focused follow-up](calibration-focused.md), job 32720828, also completed and its saved
outputs were independently checked. Fresh-puzzle accuracy was 35/256 with clues versus
32/256 without, while 28/64 clue-bearing groups had mixed rewards. The
[model viability matrix](model-viability-matrix.md) subsequently completed through A7:
native thinking scored 30/64 versus 14/64 for matched non-thinking, with a clearer
multi-clue advantage. Historical parsing mixed thinking and final-answer tags and
truncation remained common. The repaired ordinary-GRPO pilot below completed; the current calibration question is
which task region offers headroom, handled by the [multi-configuration screen](screen-grid-v1.md).
These historical scores do not define a v2 baseline.

Start with easier task configurations. Screen code length, alphabet size and repetition,
and inspect realized clue information. Calibrate prompt/decoding/completion-budget choices
separately rather than changing everything at once. Preserve exact scoring, record all
attempted settings, and keep existing final-test data out of calibration.

Measure with the actual GRPO sampler and four completions per prompt, not only greedy
evaluation. Inspect per-prompt reward groups: 50% aggregate accuracy can hide a mixture
of always-correct and always-wrong puzzles, neither of which supplies a correctness
preference within its group. Under independent samples with success probability 0.5,
four completions have mixed rewards with probability 87.5%; measure the actual mixed
frequency because real puzzles and outputs need not follow that simplifying assumption.

Separate reasoning mistakes, formatting errors and truncation. Report uncertainty, mixed
groups per generated token, and comparisons with clue-blind/random legal-code baselines.
Shrinking the code space until guessing reaches 50% would not establish clue use.
Avoid duplicate or symmetry-equivalent puzzles masquerading as independent evidence.

**Evidence sought:** a documented configuration and frozen generation setup with
usable within-prompt reward variation and reliable clue-based solving on separate
calibration puzzles. A bounded ordinary-GRPO probe can test learnability before this
ideal starting point is reached; ~50% accuracy is not a mandatory gate.

## 2. Show that ordinary GRPO learns in that region

Use static/uniform training on the calibrated region before introducing adaptive selection.
The [implemented v3 pilot](solver-pilot-v3.md) uses one shared final-answer contract,
252 training puzzles, 36 dev puzzles and 72 final-test puzzles, with held-out structural
families and balanced secret codes. The GPU preflight verified one effective update and
identified duplicate thinking tags as a major source of zero rewards. The paired prompt
check favored native thinking, and training continued from ten to fifty updates using
the native prompt and final-code correctness reward. The
[frozen base-versus-adapter final-test comparison](solver-final-test-v3.md) completed
flat: base 113/144 versus the adapter's 112/144, so the +11-point development gain did
not transfer to held-out structures and that test set is spent. The
[experiment synthesis](experiment-synthesis-2026-11-12.md) details the run; the next
step is a harder task space rather than more training on the saturated configuration.

The next controlled solver questions are the [multi-configuration screen](screen-grid-v1.md)
to pick a difficulty region with headroom, and a frozen truncation policy (whether
capped completions are masked from the GRPO loss), both before any curriculum
comparison. No auxiliary format reward or automatic 50% gate is added.

**Done when:** solver improvement is reproducible beyond the just-trained examples,
on a task region with enough headroom to matter. Benchmark v1 showed improvement on
train and dev but a flat result on held-out structures; repeat the learning test on
the v2 task space before expanding the curriculum experiment.

## 3. Validate block feedback and execution consistency

Check whether development accuracy can detect the progress from the intended block size
without remaining at the floor or saturating. The existing 56 binary scores change in
1.79-point steps, so a calibrated replacement or revised feedback interval may be needed.
Keep feedback evaluation cost affordable and separate from training cost.

Use unchanged-checkpoint controls and identical-block replay to distinguish learning from
execution variability. The recorded pilot diverged before adaptive selection changed its
chosen configurations. Match initial weights, tasks, seeds, software and hardware; compare
token IDs, rewards, optimizer state, adapter hashes and outputs. Document determinism limits.

The in-flight `curriculum-v1` controller port reframes this step once merged: paired
gains would come from a frozen feedback task set disjoint from every benchmark split,
and dev would be measured only at baseline and run end, with separate cost counters.
Until it lands, feedback reuse of dev data remains the recorded limitation.

**Done when:** block feedback can distinguish useful updates from execution noise and
the observed variability is understood well enough to support a curriculum comparison.

## 4. Build up difficulty and test adaptive allocation

Expand from the working region to a range of configurations, retaining a meaningful learning
frontier as the solver improves. The [multi-configuration screen](screen-grid-v1.md) is
the instrument for picking that range, including a completion-cap probe. Freeze that
experiment's task space, prompts, truncation policy and evaluation before comparing
joint and uniform selection; do not hand-adjust one arm's difficulty after results.
The `curriculum-v1` port (in progress) is meant to supply the machinery: versioned
protocol through dynamic batches, sampled batched evaluation, and feedback data
disjoint from dev. Use more
feedback opportunities, tightly matched actual training tokens, repeated seeds,
and separate evaluation data. Report exposures, completion behavior, overshoot and
total cost.

**Done when:** a controlled comparison supports a reproducible conclusion about adaptive
allocation as task difficulty increases, including a flat or negative result.

## 5. Test whether joint interactions explain any advantage

Compare joint selection with independent-attribute adaptation and a meaningful scalar
baseline at matched cost. The fixed scalar search-space proxy already exists; an adaptive
scalar baseline still needs a defined interface and implementation. Measure realized task
factors and structural novelty before claiming nonlinear interactions or generalization.

**Done when:** the experiment can distinguish joint modeling from simpler adaptive allocation.

## Supporting work alongside calibration

Index the newer run artifacts and independently reproduce their saved scores, selector
updates and costs. Keep external checkpoint locations and hashes with the result records.
This evidence housekeeping remains necessary, but it should not displace finding a viable
starting task/protocol or be mistaken for evidence that the solver learns.

## Later work

Adaptive-controller resume must restore the model, optimizer, scheduler, selector,
task-source RNG, cost ledger and report/checkpoint lineage together. The static v3 pilot
supports explicit checkpoint continuation within its documented scope.
Other task families, cross-task transfer and existing-dataset selection are conditional
extensions after the Mastermind results justify further study.

## Historical plans

The [post-baseline roadmap](experiment-roadmap.md) and
[selective-training cluster handoff](next-experiments-cluster-handoff.md) are retained for
provenance. Their old deadlines, budgets and missing-feature lists are not the current roadmap.
