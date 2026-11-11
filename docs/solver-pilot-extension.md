# Continue the solver pilot to fifty total updates

This continuation completed as job 32960877. The next step is the
[frozen final-test comparison](solver-final-test-v3.md).

The extension resumes the completed H200 run, job 32872235, at `checkpoint-10` and
performs updates 11–50. It retains the v3 native prompt, final-answer scorer, frozen
data, training seed 44, constant learning rate and GRPO settings. It evaluates the
18-puzzle monitor at update 25, the full development set at update 50, and the no-clue
monitor control at the end.

## Submit on Bouchet

Keep the original run directory, including its checkpoint, input snapshots, rollout
journals and evaluation files. The final `adapter/` folder alone lacks optimizer and
RNG state. From the repository root:

```bash
git pull --ff-only
sbatch --account=pi_ref4 --partition=gpu_h200 --gpus=h200:1 --time=08:00:00 \
  scripts/solver_pilot_bouchet.sbatch --train \
  --config configs/solver-pilot-v3-extend.json \
  --resume-from runs/solver-pilot-32872235/checkpoint-10 --max-seconds 27000
```

For an H100, change both allocation flags to `--partition=gpu_h100 --gpus=h100:1`.
H200 matches the source run's GPU type. A change of GPU model can change numerical
results; it is recorded by the new run. Neither command specifies a hostname.

The eight-hour allocation contains a 7.5-hour process budget. The completed H200 pilot
measured about 56 minutes of training for ten updates. Extrapolating forty more updates
gives roughly 3.75 hours. The monitor evaluation, final full-dev evaluation and no-clue
control add about 1.75 hours at the earlier rates, giving roughly 5.5 hours before
setup and runtime variation. The allocation includes headroom. Longer generated
responses or changing training behavior can alter that estimate.

The original baseline, unchanged-checkpoint control and earlier evaluation points
are copied into the new run and reused. This preserves the original reference for the
learning trajectory. The continuation schedules 144 new evaluation responses.
Final-test generation remains a later explicit step.

## What resume restores and checks

The runner checks the checkpoint's model, dataset, protocol and seed against the current
configuration before loading a GPU model. It verifies adapter tensor identity, required
optimizer/scheduler/RNG files and the completed training ledger. The new output folder
includes a checkpoint snapshot and parent metadata, so the parent artifacts stay intact.

Transformers restores adapter weights, optimizer moments, scheduler state, global step
and RNG through `Trainer.train(resume_from_checkpoint=...)`. The runner reconstructs
the sampled/consumed token ledger, restores rollout numbering and GRPO's microstep
position, and checks the first resumed batch against the expected sampler sequence.
Training rejects an incompatible state rather than silently starting a fresh optimizer.

The supported path is the static, single-GPU v3 pilot with fully consumed generation
batches, one GRPO iteration, and a checkpoint within the first sampler epoch. The frozen
252-puzzle pool supports the requested checkpoints at updates 10 and 25 before update
50. Resume across later sampler epochs requires additional sampler-state support.
This implementation extends ordinary-GRPO training; adaptive-controller resume remains
outside this entrypoint.

The token safety ceiling becomes 50 x 16 x 8,192 = 6,553,600 cumulative completion
tokens. It includes the original 827,934 training tokens. The stop target is global
update 50. Updates, response identities and costs continue from the saved checkpoint.
An interrupted extension can resume from its completed update-25 checkpoint into a
fresh output folder using the same command with that checkpoint's path.

## Inspect and return results

The output is `runs/solver-pilot-NEW_JOBID/`:

```bash
tail -f slurm-NEW_JOBID.out
cat runs/solver-pilot-NEW_JOBID/resume_restoration.json
cat runs/solver-pilot-NEW_JOBID/report.md
tar -czf solver-pilot-NEW_JOBID.tar.gz -C runs solver-pilot-NEW_JOBID
```

`resume_restoration.json` records the restored adapter, optimizer and scheduler steps,
RNG restoration, and first-batch validation. Checkpoints at 25 and 50 save optimizer,
scheduler, RNG, adapter identity and cumulative cost state. If the process stops at an
optimizer boundary because of its time budget, it also requests a checkpoint there.

The report includes original and new evaluations with their global update numbers.
`summary.json` distinguishes `optimizer_updates` (cumulative), `new_optimizer_updates`,
`training_cost` (cumulative), `new_training_cost`, newly sampled evaluation tokens and
inherited evaluation tokens. Session timing excludes work already done in the parent.
The artifact bundle includes the inherited raw responses for independent rescoring.

## Validation

CPU preparation was tested against the actual `checkpoint-10` archive. A real tiny-model
GRPO test using the pinned Transformers, TRL, PEFT and Accelerate versions compared an
uninterrupted run with a saved-and-resumed run. It matched task order, sampled tokens,
Python/NumPy/Torch RNG state, optimizer moments, scheduler position and final adapter
weights. A mocked runner integration test verifies updates 11–50, evaluation/checkpoint
25, final checkpoint 50 and separation of inherited versus new costs.

The real CPU test used Torch 2.11; the archived cluster run used Torch 2.14.1 and CUDA.
GPU resume remains to be validated by the submitted job. Bitwise equivalence across GPU
types is not established by the CPU test.
