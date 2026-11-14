# ACG-RL experiment synthesis and proposed next phase

**Results reviewed November 12, 2026; approved for publication November 14, 2026.**
This report consolidates the earlier experiment
records and the locally reviewed cluster archives through final-test job 33027826.
The proposed next phase has not been implemented or submitted.

## Current conclusion

The solver, optimizer, evaluation and checkpoint-continuation paths are operational.
The native prompt gives Qwen3-1.7B substantial ability on the focused Mastermind region.
Fifty ordinary-GRPO updates improved development performance, but the selected adapter
did not improve the independent structural final test.

| Frozen v3 measurement | Pinned base | Update-50 adapter | Change |
| --- | ---: | ---: | ---: |
| Full development accuracy | 53/72 (73.6%) | 61/72 (84.7%) | +11.1 percentage points |
| Final-test accuracy | 113/144 (78.5%) | 112/144 (77.8%) | -0.7 percentage points |
| Final-test unfinished/capped outputs | 24/144 (16.7%) | 29/144 (20.1%) | +5 responses |
| Final-test parseable wrong answers | 7/144 | 3/144 | -4 responses |
| Final-test completion tokens | 733,747 | 767,731 | +4.6% |

The final-test result supports a flat generalization outcome for this run. One fewer
correct response does not establish that training systematically harms the model.
It also does not support a claim that the development gain transfers to new structures.
There is one training seed, one evaluation sampling recipe, six test structures and
two sampled responses per puzzle. A descriptive structure-resampling interval for the
test change is approximately -9.7 to +6.9 percentage points.

The project can now ask its research question using a functioning baseline. The next
phase should define a useful multi-configuration task space, carry the repaired protocol
into the adaptive controller, and compare joint selection against uniform selection
under matched compute. A successful uniform-versus-base result is useful evidence,
but it is not a technical prerequisite for asking whether adaptive allocation helps.

## What the project is testing

ACG-RL asks whether selecting joint combinations of task properties improves learning
efficiency. Mastermind provides unique secret codes, exact constraint verification and
controllable problem properties. The current joint selector maintains a value estimate
for each legal configuration and updates its sampling distribution from measured
post-training improvement. The independent selector instead updates attribute-level
estimates. The scalar implementation is currently a fixed search-space proxy.

The recent solver experiments held the configuration fixed at length two, three symbols,
repetition allowed, maximum clues six and overlap zero. There are nine legal secret
codes, giving an 11.1% uniform-guessing expectation. These experiments diagnose solver
behavior and ordinary GRPO. They do not compare curriculum strategies.

## Completed experiment sequence

### Earlier implementation and adaptive pilot

The older baseline record reported 0/112 at both 256- and 2,048-token caps. An October
static pilot subsequently changed development correctness from 3/56 to 4/56 after
twenty updates. An operational joint/uniform comparison later finished at 6/56 and
4/56 respectively, from 5/56 each. That comparison had three feedback blocks and a
7.51% realized training-token mismatch. Outputs diverged before the selected curricula
differed. Those results established implementation progress while leaving ACG efficacy
unresolved. Their protocol differs from v3, so the scores do not form one learning curve.
[Earlier baseline](baseline-2026-10-17.md),
[static pilot](reward-audit-2026-10-18.md),
[joint/uniform pilot](joint-uniform-results-30195775.md).

### Calibration and prompt diagnosis

| Experiment | Main result | What it established |
| --- | --- | --- |
| Initial calibration, 32713133 | Selected region scored 7/16 in screening and 2/16 on reserved confirmation | The promising screening average did not replicate |
| Focused calibration, 32720828 | Fresh puzzles scored 35/256 with clues and 32/256 without | Mixed rewards alone did not establish reliable use of clues |
| Viability stage 1, 32725929 | Original prompt 9/64; explicit rules 16/64; worked examples 25/64 | Prompting materially changed observed success |
| Viability stage 2, 32806933 | Matched non-thinking A6 scored 14/64; native-thinking A7 scored 30/64 | Native thinking helped, including on multi-clue inputs |

In stage 1, worked examples solved 16/16 single-clue responses but only 9/48 multi-clue
responses. In stage 2, native thinking increased multi-clue correctness from 7/48 to
22/48. Raising the output cap alone from 2,048 to 8,192 gave 15/64 versus 14/64 at
matched non-thinking settings. All of these jobs performed zero optimizer updates.

The historical whole-completion parser both rejected some correct final responses and
credited some answer tags that appeared only inside reasoning. Those historical scores
retain their original definition. Improvements across changed prompts, thinking modes
or scorers cannot be attributed to training.
[Initial calibration protocol](calibration.md),
[focused protocol](calibration-focused.md),
[matrix design and results context](model-viability-matrix.md).

### Memory, scheduling and a real optimizer update

The allocator diagnostic, job 32736086, reproduced sixteen responses from a previously
problematic A6 batch. Expandable CUDA segments reduced peak reserved memory from
46.980 to 23.186 decimal GB. Batch time remained about 840 seconds, and all sixteen
saved response texts matched. This resolved the observed memory-allocation pressure
without demonstrating a speedup. The full subsequent stage 2 took about 81.7 minutes.

An environment guard also rejected a historical rerun that changed GPU type relative
to its reference. Current learning and final-test jobs measure their own baselines on
the allocated GPU. H200 is the preferred default, with an H100 alternative.

The one-update v2 preflight, job 32830003, changed adapter weights, recorded 224 optimizer
state entries and consumed all 62,384 sampled training completion tokens. Repeating
evaluation without an update reproduced the baseline token IDs exactly. Under the
strict format reward, three of four groups were mixed. Five failures contained a
correct final code after duplicate thinking closes; two were truncated.

Offline v3 rescoring changed those training responses from 9/16 to 14/16 correct, and
the dev before/after counts from 1/8 to 3/8 into 6/8 to 7/8. The actual preflight update
used the old strict reward. The rescored figures describe saved outputs and cannot
be presented as a training run performed with v3 rewards.

### Native-prompt comparison and the v3 contract

The paired prompt check used four dev puzzles and four responses per puzzle per arm.

| Measurement | Explicit thinking instructions | Native-thinking prompt |
| --- | ---: | ---: |
| Strictly accepted correct responses | 6/16 | 13/16 |
| Duplicate thinking closes | 5 | 0 |
| Correct responses rejected only for redundant closes | 2 | 0 |
| Cap hits | 4 | 2 |
| Mixed groups containing a valid wrong answer | 0 | 1 |

Native thinking improved three puzzles and tied on the fourth. This small development
comparison selected the native prompt. Its raw responses were not supplied locally;
the table reproduces the provided JSON summary and has that narrower evidence status.

The v3 outcome scorer extracts the last complete answer tag from the final segment
before consulting the target. It permits answer-only output and redundant thinking
closes, validates code legality and rewards an exact solution match. Answers inside
unclosed reasoning are excluded. Format compliance, parseability and truncation are
reported alongside correctness. Native thinking is supplied by Qwen's chat template.
[Scoring contract](solver-pilot-v3.md).

## Ordinary-GRPO learning trajectory

Job 32872235 performed ten v3 updates on H200. Job 32960877 restored checkpoint ten's
adapter, optimizer, scheduler, RNG and token ledger and continued to fifty updates.
The resumed task sequence matched the expected sampler stream through all fifty
batches. Adapter hashes changed at every update, and recorded losses/gradients were finite.

| Evaluation cohort | Base | Update 5 | Update 10 | Update 25 | Update 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full dev, 36 puzzles/two samples each | 53/72 | — | 55/72 | — | 61/72 |
| Fixed 18-puzzle monitor | 27/36 | 31/36 | 29/36 | 30/36 | 32/36 |
| Monitor without clues | 4/36 | — | 4/36 | — | 3/36 |

The final development monitor shows a large clue advantage, 32/36 versus 3/36. The
earlier unchanged-checkpoint repeat reproduced every baseline sample token. Evaluation
therefore detects weight-dependent changes, while the full-dev trajectory gives a
modest early gain and a larger gain after extending training.

The fifty updates sampled 800 responses from 200 distinct training puzzles and consumed
4,051,197 completion tokens. Of 200 four-response groups, 114 were mixed, 83 were all
correct and three were all wrong. Only nineteen mixed groups included a valid wrong
answer. The other 95 mixed groups paired correct answers with unfinished outputs.
Across training there were 615 correct responses, 22 parseable wrong answers and 163
cap-hitting outputs without extractable final answers.

This matters for interpreting learning: much of the measured relative signal concerned
successful answer delivery within the token budget. The generator and model can solve
many puzzles, but aggregate mixed-group frequency overstates the amount of variation
between correct and wrong completed answers.
[Ten-update protocol](solver-pilot-v3.md),
[checkpoint continuation](solver-pilot-extension.md).

## Independent final test

Job 33027826 evaluated the pinned base and the frozen update-50 adapter with zero
optimizer updates. The 72 test puzzles span six structures excluded from train and dev.
Both models used the same prompts, sampling convention, prompt-local seeds, two outputs
per puzzle and 8,192-token cap. The selected adapter and method were fixed before this
evaluation. Frozen identity checks and independent rescoring agree with the report.

| Final-test output | Base | Trained |
| --- | ---: | ---: |
| Correct final code | 113 | 112 |
| Parseable wrong code | 7 | 3 |
| Unfinished/capped response | 24 | 29 |
| Accuracy among parseable outputs | 94.2% | 97.4% |
| Mean generated tokens per response | 5,095 | 5,331 |

Eighteen puzzles improved, seventeen worsened and thirty-seven tied. Four structures
improved and two worsened, with losses in those two offsetting the other gains. The
conditional accuracy increase is calculated on a smaller and changed set of completed
answers; it cannot alone establish improved reasoning. Every unparseable final-test
response hit the cap. Strict-format and parseability rates agreed, so duplicate-tag
rejection is no longer the failure explaining these scores.

The final set includes twelve two-clue and sixty three-clue puzzles. Base/trained
correctness was 14/24 versus 16/24 on two-clue outputs and 99/120 versus 96/120 on
three-clue outputs. The dev set contained only three-clue puzzles. Difficulty composition
should be documented, but that mismatch alone does not explain the result: the
three-clue test subset also failed to reproduce the development gain.

The frozen scorer, target identities and source hashes matched. All 288 responses were
rescored with both the shared scorer and an independent extractor. Dataset solutions,
structural separation, token counts, EOS/cap flags, selected adapter files and paired
summaries were checked. No optimizer update occurred. Token IDs were not independently
decoded with a second tokenizer instance, and GPU runtime internals were not replayed.
[Frozen comparison specification](solver-final-test-v3.md).

## Compute and engineering outcome

| Recent run | Runner time | Training time | Evaluation time |
| --- | ---: | ---: | ---: |
| Ten-update H200 pilot | 4 h 59 min | 56 min | 4 h 2 min |
| Forty-update H200 continuation | 5 h 28 min | 3 h 42 min | 1 h 45 min |
| Independent final test | 5 h 9 min | Zero | 5 h 8 min |

Times exclude queue and outer setup. Reusing the original baseline reduced continuation
overhead. The recent v3 sequence consumed approximately 4.05 million training completion
tokens and 3.13 million evaluation completion tokens. Failed earlier jobs and setup
costs are additional. Evaluation throughput is a material research-budget constraint.

The retained capabilities include exact task verification, a versioned shared scorer,
frozen structural splits, paired sampled evaluation, unchanged-checkpoint controls,
auditable costs, adapter identities and tested static checkpoint continuation. Those
are reusable infrastructure for the curriculum study.

## Proposed path forward

### 1. Close and preserve this benchmark phase

Record the primary final result as 113/144 versus 112/144. Keep checkpoint fifty,
the frozen selection and raw outputs. The current final test has now been observed;
future method selection should use development data, with a new reserved test for the
next benchmark version. Further training on the same small configuration is a lower
priority than building the task distribution required for the ACG question.

The current train/dev/test partition assigns all 51 canonical structures in this
focused region to one of the splits. A broader benchmark also provides room for new
structural holdouts. A model switch is unnecessary for the next bounded phase because
the current model already solves most of these test puzzles before training.

### 2. Prepare one bounded multi-configuration pilot

Use Qwen3-1.7B and the native final-answer protocol. A concrete candidate grid is
lengths {2, 3}, alphabets {3, 4} and repetition {allowed, disallowed}, with maximum clues
six and overlap zero held fixed. This is a proposed eight-cell task space for review.
The search spaces range from six to sixty-four legal codes. Retain both easy anchors
and harder cells when measured behavior supports meaningful allocation choices.

Use a small train/development-only screen, for example eight puzzles and four responses
per cell, with an explicit generation budget. Measure correct/valid-wrong/capped
outputs, within-prompt reward variation, actual clue information and token costs. The
aim is to identify configurations with different training value. Approximately 50%
success remains a heuristic; there is no automatic accuracy gate.

Freeze a larger, feasible dataset version covering the selected cells. Separate the
selector's repeatedly used feedback data from model-selection development data and
the final test. Report both fresh puzzle IDs within familiar structures and genuinely
held-out structures. Balance or stratify code targets and realized clue patterns so
the comparison does not silently change its difficulty distribution.

### 3. Address the measured length problem with a declared ablation

Truncation is now the dominant unresolved output failure. The proposed pilot should
retain plain GRPO as a reference and, if capped outputs still dominate reward groups,
compare one explicit variant that masks truncated completions from the training loss.
Evaluation should continue counting unfinished answers as failures. This tests a
training intervention while keeping the reported task success definition fixed.

DAPO reports reward noise from overlong samples and studies overlong filtering and
length-aware penalties. That motivates an ablation, rather than assuming its result
transfers to this 1.7B LoRA experiment. Select and freeze a common training policy
before comparing curriculum strategies. [DAPO, section 3.4](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf).

### 4. Carry the validated method into the existing controller

The current adaptive entrypoint still uses the older original prompt, non-thinking
evaluation and a fixed 2,048-token cap. The shared trainer also currently rejects a
versioned protocol combined with its online task source. The focused prompt builder
hardcodes two-integer answers and repetition-allowed wording. These are concrete
integration tasks before the proposed multi-configuration comparison.

Generalize prompt construction from task configuration, thread the shared protocol
through dynamic training batches and controller evaluation, and use paired sampled
feedback with isolated RNG and cost counters. Preserve exact target-blind extraction.
The implementation should pass its existing model/optimizer-continuity and cost checks
through the normal curriculum entrypoint.

Batching evaluation across several prompts is another useful implementation task.
Freeze the new batching convention and validate it with an unchanged-checkpoint repeat
and a fresh baseline. Size feedback frequency from measured noise and cost rather than
reusing the old 56 binary scores or evaluating the entire benchmark after every block.

### 5. Run the actual curriculum comparison

Compare uniform and joint selection from the same pinned initialization, with the same
task space, solver settings, evaluation and actual training-token budget. Use multiple
feedback opportunities, retain all generation costs and report whole-update budget
overshoot. Check the identical first block before attributing any later divergence to
selection. Freeze the comparison before launching it, including the interpretation
of a flat or negative result.

Uniform performance may remain flat while a useful curriculum improves it. Requiring
uniform GRPO to beat the base first would make that possibility impossible to test.
The practical prerequisites are a working update path, an informative task distribution
and comparable measurement; the first is now established.

Repeated training seeds belong in the eventual comparative evidence. A specific claim
that joint interactions matter additionally needs the independent-attribute selector
and an appropriate scalar comparator. The existing fixed scalar proxy should be
described accurately when used. These comparisons follow the first controlled
uniform/joint pilot and should not displace preparing its validated protocol.

## Immediate deliverable for the next implementation

The recommended next implementation is a versioned multi-configuration pilot that
reuses the native prompt and final-answer scorer, provides efficient paired evaluation,
and is compatible with the controller's dynamic task batches. Its first cluster job
should measure the proposed grid and costs on train/development data. The resulting
frozen task space and declared length policy then define the joint-versus-uniform run.
Another long run of the current single-configuration setup is not the recommended next
experiment.

## Evidence inventory and limitations

The earlier published [isolated experiment record](isolated-experiments-2026-11-10.md)
documents calibration, viability, allocator and prompt checks. The newer raw archives
are `solver-pilot-32872235.tar.gz`, `solver-pilot-NEW_32960877.tar.gz` and
`solver-pilot-33027826.tar.gz`. Local verification JSON files preserve recomputed
results and hashes. Raw model/optimizer artifacts remain outside Git.

Final-test source commit is `24b8008`, with forty-two source-file hashes verified. Its
archive SHA256 is `cbf49395d3b5c1d89284dd3148271284b9e4d07da6cea4d375e8f076387bc1f1`.
The selected adapter tensor hash is
`48b9f447f97f330e606649f7d5c456befbdb47eed9c2f255cfef9fb8ca88b4dd`.
The final test-file hash is
`9e03434ce650523e5bcfd190164e327a7cc98d245afb71153f37559d87ec37f8`.

Older adaptive outcomes are supported by committed records with the evidence limits
stated there. Calibration and viability outputs were independently reviewed locally;
the prompt-check figures rely on the supplied summary. Each stage retains its original
scoring definition. The current synthesis proposes the next phase and does not claim
successful ACG, reliable general solver improvement or a measured result on the proposed
broader grid.
