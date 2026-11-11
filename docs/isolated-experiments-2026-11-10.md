# Understanding the solver before testing adaptive curricula

Experiment record reviewed for publication.

This record explains the isolated experiments used to diagnose ACG-RL's solver and
evaluation pipeline. The sequence led to a native-thinking prompt, an outcome-based
answer scorer, and a prepared ten-update ordinary-GRPO learning experiment. The
available results establish an effective optimizer update and identify substantial
prompt and formatting effects. Reproducible held-out learning and an advantage from
adaptive curriculum selection remain open research questions.

## Research motivation

ACG-RL studies whether selecting joint combinations of problem properties improves
language-model reinforcement learning under a fixed compute budget. Mastermind provides
procedurally generated, uniquely solvable puzzles with exact verification. The solver
must infer a secret code from guesses and their exact-position and misplaced-symbol
counts. The generator controls properties such as code length and alphabet size.

The immediate concern was whether the solver received enough useful reward variation
and whether evaluation measured its progress. We therefore examined task difficulty,
clue interpretation, prompting, decoding, output length, response extraction and the
actual optimizer update before extending the curriculum comparison.

The solver throughout this sequence was Qwen3-1.7B. The focused region used length-two
codes, three symbols and allowed repetitions, giving nine legal codes. Uniform guessing
therefore has expected accuracy 1/9, or 11.1%.

A no-clue control removes the puzzle constraints while retaining the answer space. It
helps reveal preferred output codes and guessing. A mixed group contains both successful
and unsuccessful completions of the same prompt. GRPO uses differences within these
groups to construct relative advantages. We inspect whether unsuccessful responses
contain valid wrong codes, malformed output or unfinished reasoning. Approximately 50%
success was an initial calibration heuristic. The actual learning signal depends on
within-prompt reward variation and subsequent held-out improvement.

## Initial calibration and fresh-puzzle confirmation

Job 32713133 screened seven task configurations and confirmed the selected region on
reserved puzzles. Each selected-region puzzle received four sampled completions.

| Selected-region measurement | Screening | Reserved confirmation |
| --- | ---: | ---: |
| Correct responses | 7/16 (43.75%) | 2/16 (12.5%) |
| Mixed four-response groups | 2/4 | 2/4 |
| Valid answer format | 15/16 | 15/16 |

Four screening successes came from one simple elimination puzzle. The lower reserved
score motivated a focused follow-up rather than accepting the screening average as a
stable operating point.

Job 32720828 repeated sampling on eight original and sixteen fresh puzzles, using four
groups of four responses per puzzle and clue condition. On the fresh puzzles:

| Measurement | Result |
| --- | ---: |
| Correct with clues | 35/256 (13.7%) |
| Correct without clues | 32/256 (12.5%) |
| Mixed clue-bearing groups | 28/64 |
| Valid clue-bearing responses | 204/256 |

The fresh clue advantage was three responses, or 1.17 percentage points. Saved outputs
showed feedback-interpretation errors. This motivated changing the prompt and generation
protocol while holding the focused task region fixed. Both calibration jobs performed
zero optimizer updates. Their different hardware and seeds also prevent treating the
score difference between jobs as a learning trajectory.

## Isolating prompt, sampling and thinking effects

The viability matrix used sixteen fixed puzzles and four responses per puzzle per arm,
with paired no-clue controls. Stage 1 completed in job 32725929. The long-output and
thinking controls subsequently completed in job 32806933.

| Arm | Intervention | Correct with clues | Correct without clues |
| --- | --- | ---: | ---: |
| A0 | Original baseline | 9/64 | 6/64 |
| A1 | Changed answer-format instruction | 8/64 | 11/64 |
| A2 | Explicit feedback rules | 16/64 | 6/64 |
| A3 | Rules and worked feedback examples | 25/64 | 10/64 |
| A4 | A3 prompt with changed sampling | 19/64 | 12/64 |
| A5 | Worked examples, thinking-comparison sampling, cap 2,048 | 15/64 | 11/64 |
| A6 | A5 with cap 8,192 | 14/64 | 12/64 |
| A7 | A6 with native thinking enabled | 30/64 | 8/64 |

A0–A3 isolate successive prompt changes. Most of A3's improvement occurred on the four
single-clue puzzles: 16/16 correct, compared with 9/48 on multi-clue puzzles. Several
single-clue inputs were structurally similar to the worked examples.

A5–A6 compare the output cap at matched settings. Increasing the cap alone produced
14/64 versus 15/64 correct. A6–A7 compare native thinking at matched sampling and cap.
Native thinking increased observed multi-clue correctness from 7/48 to 22/48. These
results supported keeping the model and testing a better-defined learning protocol.

All matrix arms performed zero optimizer updates. These scores use the historical
whole-completion parser. Inspection of A7 found correct final answers rejected because
reasoning contained additional answer tags, and successes credited to answer tags
inside reasoning without a valid tagged final response. The figures above retain that
historical scoring definition. Sixteen reused puzzles, ten symmetry structures and one
sampling seed limit generalization claims.

## Separating execution problems from solver performance

An intermediate stage-2 attempt encountered repeated CUDA allocation warnings. The
bounded allocator diagnostic, job 32736086, reproduced sixteen responses from the
earlier A6 batch using expandable CUDA memory segments.

| Measurement | Earlier batch | Allocator diagnostic |
| --- | ---: | ---: |
| Peak reserved memory, decimal GB | 46.980 | 23.186 |
| Peak allocated memory, decimal GB | 20.235 | 20.233 |
| Batch duration | 840.20 seconds | 840.08 seconds |
| Saved response text | Reference | All sixteen identical |

The diagnostic reduced reserved memory and removed the observed allocation warnings.
Runtime and sampled answers were essentially unchanged. The subsequent completed
stage 2 took about 81.7 minutes, excluding outer setup. These measurements replaced
the earlier conservative runtime assumptions for that inference workload.

A separate rerun was rejected by a reference-environment guard when its GPU type
changed. That was an execution-comparability constraint in the historical matrix.
The prepared learning experiment measures its own baseline on the allocated hardware.

## Verifying an actual GRPO update

The v2 preflight, job 32830003, evaluated four fixed dev puzzles, repeated evaluation
without updating weights, performed one training update on four training puzzles with
four responses each, and evaluated the dev puzzles again.

| Check | Observed result |
| --- | --- |
| Optimizer updates | 1 |
| Adapter tensors | Changed after training |
| Optimizer state | 224 parameter entries recorded |
| Unchanged-checkpoint repeat | Every baseline sample reproduced identical token IDs |
| Training completion tokens | 62,384 generated and consumed, zero unused |
| Evaluation completion tokens | 138,274, recorded separately |
| Training call duration | About 15.1 minutes |
| Total runner duration | About 49.8 minutes, excluding outer setup |

Under v2's strict response-envelope rule, 9/16 training responses were correct and
three of four groups had mixed rewards. Five zero-reward responses contained correct
final codes after duplicate thinking closes. The remaining two hit the token cap.
Every parseable training answer was correct.

| Scoring view of the saved preflight responses | Train | Dev before | Dev after |
| --- | ---: | ---: | ---: |
| Recorded strict v2 score | 9/16 | 1/8 | 3/8 |
| Offline v3 final-answer rescoring | 14/16 | 6/8 | 7/8 |

The second row applies the later outcome scorer to saved text. The actual optimizer
update used the first row's reward rule. After rescoring, only one training group
remained mixed, owing to truncation. The optimizer and accounting checks passed, but
one update on four dev puzzles provides limited evidence about useful solver learning.

## Removing explicit thinking-tag instructions

The paired prompt check compared the explicit-thinking prompt against a simpler prompt
that delegates thinking tags to Qwen's native chat template and asks for a tagged final
code. Both arms used the same base adapter, four dev puzzles, prompt-local seeds,
sampling settings and four responses per puzzle. The run performed zero updates.

| Measurement | Explicit thinking instructions | Native thinking |
| --- | ---: | ---: |
| Correct under the strict scorer | 6/16 | 13/16 |
| Duplicate thinking closes | 5 | 0 |
| Correct responses rejected for redundant closes | 2 | 0 |
| Responses at the token cap | 4 | 2 |
| Mixed reward groups | 1/4 | 3/4 |
| Mixed groups containing a valid wrong answer | 0 | 1 |

Native thinking improved three puzzles and tied on the fourth. Even after diagnostically
recovering the explicit prompt's two correct responses with redundant closes, the
comparison was 13/16 versus 8/16. The supplied summary reports sampling durations of
about 9.2 and 10.9 minutes for the native and explicit arms respectively.

These results selected the native prompt. The four puzzles cover two symmetry
structures and were development inputs used for method selection. The 81.25% native
score describes this sample. Raw responses for this prompt check have not been supplied
for independent rescoring, and its Slurm job ID was absent from the supplied summary.

## Scoring policy and the next learning experiment

The literature review showed several approaches. DAPO describes verifiable final-answer
correctness as its outcome reward. Reasoning Gym's released extractor selects the last
complete answer tag. DeepSeek-R1-Zero and Logic-RL also use explicit format rewards.
We selected a final-answer reward with format reported separately for this experiment.
[DAPO, section 2.4](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf),
[Reasoning Gym extractor](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/utils.py),
[DeepSeek-R1-Zero, section 2.2.2](https://arxiv.org/html/2501.12948v1),
[Logic-RL, section 2.2](https://arxiv.org/html/2502.14768v1).

The implemented v3 scorer takes the final segment after the last thinking close, when
present, and selects its last complete answer tag before consulting the target.
It permits answer-only output and duplicate thinking closes. An unclosed thinking
block prevents treating an answer inside reasoning as a final submission. The code
must satisfy syntax and legality checks and exactly match the unique solution.
Formatting, parseability and truncation remain visible diagnostics.

The prepared experiment uses ten uniform GRPO updates with the native prompt, a fresh
baseline and evaluation at update five. Frozen splits contain 252 training, 36 dev and
72 test puzzles with structural separation and balanced secret-code coverage. Baseline
and final evaluation use the full dev set; the intermediate check and controls use an
18-puzzle monitor. There are 288 planned evaluation responses. Final-test evaluation
requires a later explicit invocation after method choices are frozen.

The implementation is committed at `6977177` and passed 185 CPU tests, including a
mocked ten-update integration test. Results from this ten-update GPU experiment have
not yet been provided. Its learning trajectory is the next evidence to review.
The detailed command and scoring contract are in the [v3 run guide](solver-pilot-v3.md).

Future learning submissions prefer H200 and H100 GPUs. The launcher now defaults
to one H200; an H100 override is documented. Slurm selects the hostname. Earlier timing
figures were measured on the hardware recorded in each archive, principally L40S for
the later diagnostics. They do not establish an H100/H200 runtime.

## Evidence and publication scope

The local source artifacts are `calibration-32713133.tar.gz`,
`calibration-focused-32720828.tar.gz`, `viability-32725929.tar.gz`,
`viability-32733036.tar.gz`, `viability-memory-32736086.tar.gz`,
`viability-32806933.tar.gz`, `solver-pilot-32830003.tar.gz`, and the supplied prompt-check
JSON summary. Intermediate failures and partial archives are retained as diagnostic
history. This record includes selected results in tables; raw archives and model/optimizer
binaries remain outside Git.

The calibration and viability archive reviews recomputed stored completion scores,
group arithmetic and cost summaries. Initial calibration archives record dirty checkouts
without identifying changed files, limiting exact source reconstruction. Later reviewed
viability archives recorded matching source hashes and untracked output files. Token
IDs were not independently decoded using a second tokenizer instance. Most durations
are runner/sampling measurements rather than total Slurm allocation accounting.

The preflight was independently rescored from its saved responses, and its cost ledger
was reconstructed. The prompt-check table reproduces the supplied summary and has a
different evidence status because its raw responses are unavailable locally. These
distinctions define the evidence available for the conclusions in this record.
