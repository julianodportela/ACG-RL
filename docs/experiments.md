# Experiment protocol

## 1. Calibrate before training

Generate a versioned grid; run Qwen3-1.7B on development puzzles. Inspect both overall
accuracy and parameter slices, valid-answer rate, output truncation, and token use.
The pilot has too few examples for strong conclusions. Increase samples and retain
confidence intervals. Confirm that hard-dev accuracy has room to improve without
being at the floor. An all-zero or all-one signal cannot guide the selector.

Record realized clue counts and overlap when analyzing tasks. `max_clues` is an upper
bound, and `overlap` controls copying from the previous guess before filtering.
Informative-clue and uniqueness rejection can alter these distributions. Some budgets
may be infeasible and fail explicitly. This is a source of sampling bias, not evidence
of curriculum effectiveness. Clues that are the secret itself are excluded.

Freeze the final grid and benchmark manifests after calibration. For a larger final
benchmark, use fresh seeds and a new output directory. The default grid holds out the
combination `(length=4, symbols=6, max_clues=6, overlap=0.5)` for each repetition rule;
each individual factor value still occurs in training.

## 2. Estimate learning value

For a chosen configuration c and solver checkpoint theta:

1. Evaluate theta on frozen hard-dev puzzles using fixed decoding.
2. Generate a fresh training block only from c. Exclude all benchmark IDs and reserved
   OOD configurations from online generation, using the same canonical task hash.
3. Apply GRPO with exact-verifier rewards and record actual rollout/training cost.
4. Evaluate the updated checkpoint on the same hard-dev puzzles.
5. Set selector reward to the paired mean accuracy difference; update c's value.

Reuse the previous post-update evaluation as the next pre-update evaluation only if
the solver checkpoint, benchmark hash, and evaluation protocol are identical. Save
checkpoint identifiers in run metadata. The CLI checks puzzle hashes and decoding
settings, while the controller still needs to enforce checkpoint identity and provenance.

Hold block size, learning rate, generation settings, and feedback frequency constant
across methods. Keep negative gains. The paired bootstrap interval is a diagnostic;
repeated adaptive use invalidates simple claims based on one nominal 95% interval.
Gain after an update is noisy and does not identify the causal advantage over an
unselected configuration. Multiple training seeds and final tests remain necessary.

Do not use completion reward or accuracy on the just-trained examples as selector
reward. GRPO's solver reward remains binary exact correctness; the selector receives
subsequent development gain. These are two different optimization signals.

## 3. Compare curricula fairly

Compare uniform, fixed scalar proxy, independent adaptive values, and joint adaptive
values starting from the same base checkpoint, grid, data seed scheme, and solver
hyperparameters. The current scalar baseline is log search-space size, not a calibrated
model difficulty estimate. Add a calibrated scalar baseline if the pilot justifies it.
The independent selector normalizes additive scores over legal configurations; excluding
OOD configurations makes its feasible distribution conditional on that legal space.

Use at least three seeds as a first target. Track generated tokens (including rejected
rollouts), optimizer-consumed tokens, number of rollouts, and hard-dev evaluation tokens
separately. Choose and document a primary budget before running comparisons; report
total cost too. Match feedback frequency and charge or separately report its overhead.
The starter training script does not yet enforce this accounting or an equal-token stop.

Read `test_id` and `test_ood` only at predeclared final checkpoints, without feeding
those scores back into selection, hyperparameters, or benchmark redesign. Report final
accuracy, learning curves against tokens and rollouts, cross-seed uncertainty, and
selected configuration probabilities. Avoid attributing an interaction to the joint
selector without comparing additive and scalar baselines at matched cost.

## 4. Extension

Only after the single-family pipeline works: add another verifiable task family and
measure before/after changes on separate development sets by family. A transfer matrix
should retain both positive and negative changes, with untouched final evaluation per
family. This extension is outside the current starter implementation.
