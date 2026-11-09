# GPU validation of the Mastermind joint selector

> **Completed validation record; follow-on status superseded.** The comparison described below as submitted has since been recorded as completed in [job 30195775 results](joint-uniform-results-30195775.md). The raw newer run bundle is not committed with the older archives. See [current status and evidence limits](status.md).

Job 30192453 completed successfully on an RTX A5000 with 2,044 allocated GPU seconds (34m04s). Training source: `2819966f2f10faf8dff28a10ef5febc0a3765192`.

Two optimizer/feedback blocks used the fixed, balanced 14-puzzle development subset. An independent CPU re-audit verified all 32 training rewards and 42 development rewards, 33,639 sampled and consumed completion tokens, changed adapter weights, Adam step continuation from 1 to 2, fixed-pool sampling, and selector updates. No final tests were scored. Three allocator OOM warnings occurred during the first training step; the process recovered, both updates had nonzero gradient norms, and the job exited successfully.

Development accuracy remained 0/14 at initialization and after both updates. Both feedback gains were zero, so the selector probabilities correctly remained uniform. This validates the execution and accounting, but does not demonstrate improved accuracy or empirical adaptation under nonzero feedback. The all-zero paired bootstrap interval on these 14 observations does not establish population equivalence.

The full comparison was submitted as job 30195775 from separate immutable checkout commit `ec9f989c829f74c23c8377cdc5b643dfde81ca6e`; all training/feedback files match the validated source. It reuses the validation and runs uniform followed by joint, each with fresh identical initialization, all 56 training puzzles, all 56 development feedback puzzles, a 120,000 sampled completion token target, 40,000-token feedback milestones, and seed 43. The seven-hour allocation cap plus validation is 7h34m04s, below the separately approved eight-hour round ceiling. Actual overshoot and any subsequent failures must still be charged.

This is an exploratory one-seed comparison. Development data are reused for feedback; their scores are not independent final-test estimates. Report zero gains, identical configuration trajectories, and token-cost differences above 5% without changing the protocol in response.
