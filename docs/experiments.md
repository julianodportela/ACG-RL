# Method and experiment design

The [v2 transfer protocol](../results/v2-transfer-2026-11-28/README.md) defines the cross-model effect, independent replication, feedback-only checkpoint interventions and cost accounting.

Current guide, checked November 9, 2026. See [status](status.md) for completed work,
[running](running.md) for commands, and [roadmap](roadmap.md) for the next investigations.

## Research question

Can an adaptive distribution over combinations of task properties improve solver learning
over uniform selection at the same generated training-token budget? A stronger claim is that
joint selection captures interactions missed by scalar or independent-attribute baselines.
The existing one-seed pilot does not establish either claim.

Mastermind provides an exact, procedural test environment. Length, alphabet size, repetition,
maximum clues, and proposal overlap are generator inputs. The calibration/adaptive-pilot grid
varies length, alphabet size, and repetition only. `max_clues` is a ceiling: generation stops
at uniqueness. Requested overlap is applied before legality and informative-clue filtering.
Analyze realized clues and overlap rather than treating these inputs as calibrated difficulty.

## Implemented learning loop

1. Evaluate the starting solver on the frozen development set.
2. Sample one legal configuration from the selector's distribution.
3. Obtain training puzzles for that configuration and update the solver with LoRA/GRPO.
4. At the scheduled optimizer boundary, save a checkpoint and reevaluate development data.
5. Update the selected configuration from paired development-accuracy change, then continue.

The controller keeps the same model, optimizer, scheduler, and training RNG across blocks.
Each arm starts fresh. The previous post-update report is reused as the next pre-update
report only with matching checkpoint, dataset and protocol identity. Zero and negative gains
are retained. Full interrupted-run resume is unsupported even though checkpoint state is saved.

| Recipient | Signal |
| --- | --- |
| Solver / GRPO | Binary exact correctness of each generated answer |
| Curriculum selector | Mean development accuracy after a block minus before the block |

Training-batch correctness is diagnostic for selection, not the selector's objective.
Development gain measures progress associated with a block, not its causal advantage over
an unselected configuration. An all-wrong group has zero correctness-driven relative advantage;
finite losses or changed weights alone do not demonstrate useful learning.

## Selector implementations

For the joint prototype, each complete configuration c has a value V[c], initially zero:

```text
g = development_accuracy_after - development_accuracy_before
V[c] <- V[c] + 0.2 * (g - V[c])
p(c) = 0.9 * softmax(V / 0.1)[c] + 0.1 / K
```

This is a configuration-value bandit prototype. It is the implemented selection rule,
not a neural curriculum model. Raw accuracy gain is used; gain per token is reported separately.

| Strategy | Implementation | Current experiment support |
| --- | --- | --- |
| Uniform | Fixed equal probability over legal configurations | Adaptive entrypoint and recorded paired pilot |
| Joint | EWMA value per full configuration, softmax plus exploration | Adaptive entrypoint and recorded paired pilot |
| Independent | Per-feature EWMA values averaged over configuration features | Adaptive entrypoint; no completed comparison recorded |
| Scalar | Fixed weights proportional to log legal-code search-space size | Prototype only; not accepted by the adaptive entrypoint |

The scalar prototype is not an adaptive scalar learnability baseline. A claim against
scalar adaptation requires an explicit additional baseline design and implementation.

## Datasets and task sources

| Split | Use | Selector feedback? |
| --- | --- | --- |
| `train` | Solver updates | No; training reward is for GRPO |
| `hard_dev` | Paired feedback and exploratory diagnostics | Yes |
| `test_id` | Independent final evaluation on fresh training-configuration puzzles | No |
| `test_ood` | Independent final evaluation on reserved joint configurations | No |

Calibration-v1 contains 56 train, 56 development, 56 ID-test and eight OOD-test puzzles.
`hard_dev` includes all seven legal training configurations in this grid; its name does not
mean it contains only harder tasks. Puzzle IDs exclude clue order and generation-only knobs,
but do not group every equivalent structure under symbol/position relabeling.

The controller supports two explicit task-source policies:

- **Fixed pool:** sample the frozen training rows for the chosen configuration. Puzzles may
  recur between batches; each generation batch has distinct prompt IDs. This was used by the
  completed joint/uniform pilot. Development/test rows never become training examples.
- **Fresh:** generate new puzzles, excluding all benchmark IDs, previously used training IDs,
  and OOD configurations. The current calibration grid fails freshness preflight because one
  configuration has no remaining reachable IDs. Do not silently switch policies or drop it.

Both modes validate final-test inputs and their IDs for exclusion. That is distinct from
scoring final-test model outputs or using them as feedback. Dataset enlargement must respect
the finite puzzle space and structural correlations.

## Recorded pilot protocol and limitations

The [completed pilot protocol](joint-vs-uniform-protocol.md) freezes seed 43, the original
prompt, thinking disabled, a 2,048-token cap, four samples per prompt, constant learning rate
1e-5, and all seven configurations in fixed-pool mode. Each arm targeted 120,000 sampled
completion tokens, with feedback at absolute 40,000-token milestones and at most 12 updates.
Both arms ran the same development-evaluation schedule.

The recorded outcome is joint 6/56 versus uniform 4/56, from identical 5/56 baselines.
Actual costs differ by 7.51%, above the predeclared 5% tolerance. Only the third selected
configuration differed. Earlier output divergence preceded a selection difference and remains
unexplained. See [the result record](joint-uniform-results-30195775.md); it is not evidence
of an equal-cost win or a test of the specific joint-interaction mechanism.

## Requirements for the next efficacy comparison

- First calibrate a task/generation region near 50% sampled exact correctness, with frequent
  within-prompt mixed rewards and evidence of clue use. Aggregate 50% alone is insufficient.
- Demonstrate ordinary static/uniform GRPO learning in that region, then validate block
  feedback and identical-block execution before building up task difficulty and comparing ACG.
- Freeze task-source policy, data, prompt, model/base revision, loss/sampling settings,
  feedback cadence, learning-rate schedule, and execution protocol across methods.
- Match actual sampled completion tokens within a predeclared tolerance. Charge wrong,
  invalid, truncated, rejected, and unused model rollouts; report optimizer consumption separately.
- Report training prompt tokens, development-evaluation tokens, updates, exposures, and
  allocated GPU time. Equal training completion tokens do not imply equal FLOPs or total cost.
- Compare explicit checkpoint/adapter identities and actual execution settings. The generic
  learning-value CLI has fewer checks than the controller and comparison helpers.
- Repeat over training seeds; report individual results and seed variability. Puzzle-level
  intervals do not estimate training-seed uncertainty or remove adaptive development-set reuse.
- Keep independent evaluation outside the selection/tuning loop and score final tests only
  at predeclared checkpoints. Report held-out accuracy against actual cost and OOD outcomes.
- Add independent and calibrated scalar controls before attributing a benefit to interactions.

Cross-family transfer and existing-dataset selection remain later extensions. Their evaluation
would need separately frozen per-family data and measures of positive and negative transfer.

The v2 `mixed_lr` option fits one observed mixed-group indicator per training puzzle using the existing logistic attribute interactions. Its [historical forecast evaluation](../results/v2-completed-2026-11-28/mixed-groups.md) and [prospective training comparison](../results/v2-transfer-2026-11-28/mixed-comparison.md) use separate outcomes.
