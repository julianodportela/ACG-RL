# Frozen final-test comparison

The selected method is solver-pilot-v3 with the native-thinking prompt, final-answer
correctness scorer and update-50 adapter from job 32960877. The selection is recorded
in `configs/solver-final-test-v3.json` before any final-test generation. Its hashes
identify the model revision, protocol, data manifest, test inputs and exact adapter files.

## Submit on Bouchet

From the repository root, with the completed run directory available:

```bash
git pull --ff-only
sbatch --job-name=acg-final-test --account=pi_ref4 \
  --partition=gpu_h200 --gpus=h200:1 --time=08:00:00 \
  scripts/solver_pilot_bouchet.sbatch --final-test \
  --config configs/solver-pilot-v3-extend.json \
  --final-test-spec configs/solver-final-test-v3.json \
  --adapter runs/solver-pilot-32960877/adapter --max-seconds 27000
```

The internal directory name is `solver-pilot-32960877`, even though the uploaded archive
was named `solver-pilot-NEW_32960877.tar.gz`. The `adapter/` folder contains the final
update-50 weights. This job loads those weights for inference and performs zero
optimizer updates.

For H100, change the allocation to `--partition=gpu_h100 --gpus=h100:1`. Both models
are evaluated within one allocation. H200 timing is informed by the completed runs.
The eight-hour allocation contains a 7.5-hour process budget. Extrapolating the base
and final full-dev timings to twice as many puzzles gives about 5.4 hours of evaluation,
before setup and variation in test-puzzle response lengths.

## Frozen comparison

| Property | Setting |
| --- | --- |
| Base | Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Trained model | Update-50 adapter selected from job 32960877 |
| Data | 72 frozen final-test puzzles across six structures, disjoint from train/dev structures |
| Sampling | Two responses per puzzle per model; 288 total responses |
| Decoding | Native thinking; temperature 0.6, top-p 0.95, top-k 20; cap 8,192 |
| Pairing | Evaluation seed 144, hashed per puzzle; same one-prompt/two-response batching |
| Primary metric | Exact legal final-code accuracy across every sampled response |
| Diagnostics | Parseability, strict format, truncation, per-puzzle and per-structure differences |
| Training work | Zero optimizer updates |

The test set's secret codes are balanced, with eight puzzles per legal secret. Its clue
counts and structural coverage are recorded in the existing manifest. Evaluation keeps
the generation and extraction contract used during development and training. The base
is instantiated from the pinned model, and the selected saved adapter is then loaded
into that same model. Both use the same test prompts and sampling convention.

The adapter is checked before GPU model loading and copied into the job's
`frozen_adapter/` directory. The job also snapshots `final_test_spec.json`,
`final_test_selection.json`, input files and source/configuration provenance. Loading
the selected adapter is checked against its trainable-tensor hash. Evaluation checks
that weights, optimizer progress and training token counters remain unchanged.

The selection uses tensor hash
`48b9f447f97f330e606649f7d5c456befbdb47eed9c2f255cfef9fb8ca88b4dd`.
`evaluated_training_step` identifies the base as step zero and the selected model as
step fifty. Evaluation's optimizer counter remains zero for both arms.

This is the reserved generalization assessment for the frozen method. Further method
selection using these test scores would consume the holdout's independence. Six
structures and two responses per puzzle also limit the precision of any difference;
responses from related puzzles are correlated.

**Outcome (job 33027826):** base 113/144 versus the update-50 adapter's 112/144 — flat.
The set has now been observed and is **spent**: it must not steer future method
choices; the next benchmark version needs a fresh reserved test.

## Return the results

The shared launcher writes `runs/solver-pilot-JOBID/`:

```bash
tail -f slurm-JOBID.out
cat runs/solver-pilot-JOBID/report.md
tar -czf solver-pilot-JOBID.tar.gz -C runs solver-pilot-JOBID
```

The report compares the two models. `summary.json` records the paired differences,
selected checkpoint, separate diagnostics, elapsed time and evaluation tokens. Raw
responses and token IDs remain under `eval/test-base/` and `eval/test-adapter/` for
independent rescoring. If the job fails or times out, retain the Slurm log and partial
evaluation reports along with the archive.

CPU preparation was checked against the selected adapter from the actual job archive.
Tests cover incompatible selections, immutable adapter snapshots, zero-update
preparation, reporting and actual PEFT weight loading on a tiny CPU model. The GPU
final-test comparison remains to be executed on the cluster.
