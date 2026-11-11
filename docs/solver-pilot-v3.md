# Ten-update ordinary GRPO learning experiment

The ten-update run completed as job 32872235. The next learning experiment
[continues its checkpoint to fifty total updates](solver-pilot-extension.md).

The native-thinking prompt scored 13/16 on the four-puzzle prompt check, with zero
duplicate thinking closes. The explicit-thinking prompt scored 6/16, or 8/16 when
diagnostically repairing redundant closes. This development comparison selected the
native prompt for a bounded learning experiment.

## Run on Bouchet

```bash
cd ~/ACG-RL
git pull --ff-only
sbatch --account=pi_ref4 --partition=gpu_h200 --gpus=h200:1 --time=12:00:00 \
  scripts/solver_pilot_bouchet.sbatch --train --config configs/solver-pilot-v3.json \
  --max-seconds 39600
```

This starts from the pinned Qwen3-1.7B base and requests ten actual GRPO optimizer
updates. Prefer H200 or H100 for future learning submissions. The launcher defaults to
one H200, four CPUs and 64 GB system RAM. Slurm chooses an available hostname.
For an H100 submission, override both the partition and GPU type:

```bash
sbatch --account=pi_ref4 --partition=gpu_h100 --gpus=h100:1 --time=12:00:00 \
  scripts/solver_pilot_bouchet.sbatch --train --config configs/solver-pilot-v3.json \
  --max-seconds 39600
```

Both choices measure a fresh baseline on the allocated GPU. Setup retains `unset PYTHONPATH`
and the expandable CUDA allocator used in the completed preflight.

The process budget is eleven hours inside a twelve-hour allocation. This is a
conservative allocation based on L40S costs. H100/H200 runtime remains to be measured.
The earlier update took 904 seconds,
and 288 evaluation responses at the earlier two-response batching rate would take
about 6.9 hours. Together that extrapolates to about 9.4 hours. The native prompt check
ran faster, suggesting around five hours in total when extrapolated per response,
but that check used four-response batches and only four puzzles. Generation lengths,
batching and backward compute affect the estimate. The new job records actual time
and costs. A generation or optimizer update may finish after the process budget check.

## Shared final-answer contract

`LearningProtocol`, version `solver-pilot-v3`, supplies both training rewards and
evaluation scoring. The prompt is identical to the winning native-thinking arm.
Qwen's chat template enables thinking. The user message requests the tagged final code.

The extraction rule operates before comparing against the target:

1. If a thinking close is present, take the text after its last occurrence.
2. An unclosed thinking block in that candidate final segment prevents extraction.
3. Select the last complete `<answer>...</answer>` tag in the final segment.
4. Validate the code's integer syntax, length, symbol range and repetition rule.
5. Reward 1 for an exact solution match and 0 otherwise.

Answer-only responses are extractable. Redundant thinking closes do not affect a
subsequent final answer. Multiple completed final tags select the last one, even when
an earlier tag was correct. The extractor never searches for a candidate matching the
target. Answers inside an unclosed thinking block have no submitted final segment.
A capped response is scored by the same rule and separately marked as capped.

This uses the last-complete-tag convention of the released
[Reasoning Gym extractor](https://github.com/open-thought/reasoning-gym/blob/main/reasoning_gym/utils.py),
with an explicit boundary to keep reasoning-only answers out of the submitted response.
The output reward measures verifiable correctness, as in the outcome-reward approach
described in [DAPO, section 2.4](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf).

`format_valid` retains the previous strict-envelope assessment as a diagnostic.
Detailed v2 assessments are stored under `strict_format_diagnostics`.
`answer_parseable` measures whether the outcome scorer extracted a legal code.
`final_answer_accuracy` is the primary success rate across all responses.
`accuracy_given_parseable` uses extractable answers as its denominator.
Thinking closure, strict format, token-cap hits and valid wrong answers are reported
alongside correctness. There is no auxiliary format bonus.

## Training, data and evaluations

The frozen task IDs, split allocation and historical exclusions are identical to v2.
Data are stored in `data/solver-pilot-v3/`, with new prompts, protocol hashes and a new
manifest. Preparation verifies 252 training puzzles, 36 dev puzzles, 72 test puzzles
and structural separation. Training samples uniformly and may revisit examples.

LoRA r=16, alpha=32, dropout=0, constant learning rate 1e-5, beta=0.04, four completions
per training prompt, sixteen responses per generation batch and the 8,192-token cap
are retained. The safety ceiling is 10 x 16 x 8,192 = 1,310,720 completion tokens.

| Point | Evaluation |
| --- | --- |
| Step 0 | Full dev, unchanged-checkpoint repeat on the 18-puzzle monitor, monitor without clues |
| Step 5 | The same 18-puzzle monitor, plus a checkpoint with optimizer/scheduler/RNG state |
| Step 10 | Full dev and monitor without clues, plus the final checkpoint and adapter |

Evaluation samples two responses per puzzle using fixed prompt-local seeds, isolates
RNG/model state and verifies that weights and training cost counters remain unchanged.
The planned total is 288 evaluation completions, reported separately from training
cost. The step-five comparison uses matching monitor puzzles from the baseline.
Final-test generation requires a separate explicit invocation after method choices
are frozen. The ten-update run performs development evaluation only.

## Results to return

Outputs are under `runs/solver-pilot-JOBID/`:

```bash
tail -f slurm-JOBID.out
cat runs/solver-pilot-JOBID/report.md
tar -czf solver-pilot-JOBID.tar.gz -C runs solver-pilot-JOBID
```

The report shows correctness, parseability, strict format and truncation at each
evaluation. `summary.json` includes paired baseline/final and step-five changes,
no-clue controls, unchanged-checkpoint variability, training reward groups, adapter
changes and separate token/time costs. Raw responses remain available for independent
rescoring. Interrupted/incomplete outputs retain their status and partial reports.
Explicit checkpoint continuation is available through `--resume-from`; see the
[extension guide](solver-pilot-extension.md) for its supported scope and validation.

The revised scorer was checked against the saved preflight responses. It scored
14/16 training responses, 6/8 baseline dev responses and 7/8 final dev responses.
Those are offline rescoring results for the old prompt and old training update.
The v3 job measures its own baseline and learning trajectory.
