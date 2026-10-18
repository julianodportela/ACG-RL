# Development milestones

For the experiment sequence and runnable next cluster jobs after baseline calibration,
see the [experiment roadmap](experiment-roadmap.md). This page tracks implementation work.

These are suggested parallel work areas for the team; ownership can be assigned in issues.

1. **Environment calibration:** run the untrained Qwen baseline, enlarge the pilot sample,
   inspect realized difficulty/overlap/clue distributions, and freeze benchmark manifests.
   Success: useful accuracy variation and verified headroom on hard-dev.
2. **Solver training:** run the optional single-GPU GRPO pilot, validate reward alignment,
   check nonzero advantages, profile memory, and evaluate a saved adapter.
   Success: reproducible before/after hard-dev reports and a resumable checkpoint.
3. **Adaptive controller:** connect `Selector.sample`, online generation with benchmark-ID
   exclusions, a single-configuration GRPO block, paired hard-dev gain, and `Selector.update`.
   Add selector/RNG restore, checkpoint provenance, event logs, and token-budget enforcement.
   Success: interrupted runs resume consistently and never access final-test feedback.
4. **Comparison and analysis:** run all four strategies under matched budgets and seeds;
   plot accuracy versus tokens, selection weights, and OOD results. Add measured-difficulty
   and interaction ablations if time permits.
   Success: a reproducible comparison with uncertainty and total evaluation overhead.

Keep core work small enough for review. Add extensions to new task families only after
the baseline, training, and adaptive-feedback loop pass these milestones.
