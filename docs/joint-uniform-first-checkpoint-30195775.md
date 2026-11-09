# Preliminary uniform checkpoint: job 30195775

> **Superseded interim checkpoint record.** The joint arm and full comparison were subsequently recorded in [completed results](joint-uniform-results-30195775.md). Statements below about an arm not yet starting or a run continuing describe this checkpoint only.

This is an incomplete one-seed result from the uniform arm; the joint (Juliano) arm has not started. The first scheduled 40,000-token feedback milestone was evaluated after three optimizer steps and 48,970 sampled completion tokens because stopping occurs at an optimizer boundary. All sampled tokens were consumed and charged.

Accuracy on the fixed 56 development puzzles was 5/56 (8.93%) both before training and at this checkpoint. Three previously incorrect puzzles became correct, and three previously correct puzzles became incorrect. Net change: 0 percentage points, with paired-puzzle bootstrap 95% interval [-8.93, +8.93] percentage points. This interval does not measure training-seed uncertainty or establish equivalence.

An independent partial audit recomputed 48 training rewards and 112 development rewards, checked raw completion token counts, dataset and checkpoint provenance, changed adapter weights, Adam step 3, saved optimizer/scheduler/RNG artifacts, uniform selector behavior, and fixed-pool sampling. Training source remains ec9f989c829f74c23c8377cdc5b643dfde81ca6e. No final tests were scored.

The run continues unchanged toward 120,000 sampled completion tokens per arm. These observations provide no comparison of Juliano versus uniform yet. Development scores are reused as feedback and cannot be treated as independent final-test performance.
