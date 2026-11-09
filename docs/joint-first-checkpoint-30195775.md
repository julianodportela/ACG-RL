# First evaluated joint-selector checkpoint — job 30195775

> **Superseded interim checkpoint record.** Both arms now have a [completed result record](joint-uniform-results-30195775.md). Statements about pending evaluations and unfinished work below describe this checkpoint only. The early difference preceded adaptive changes to configuration selection.

This is an incomplete, one-seed development result, not evidence that adaptive selection outperforms uniform sampling.

At optimizer step 3, the joint arm had consumed 50,342 sampled completion tokens and scored 6/56 (10.71%), compared with its baseline of 5/56 (8.93%). Five puzzles changed from incorrect to correct and four changed from correct to incorrect. The gain was +1.79 percentage points; the paired-puzzle bootstrap 95% interval was [-8.93, +12.50] percentage points. This interval does not measure training-seed uncertainty.

The uniform arm's first checkpoint scored 5/56 at 48,970 tokens. Both arms initially selected the same configuration (length 2, three symbols, no repeats) with uniform probabilities. Thus the first-checkpoint difference arose before adaptive feedback affected sampling and cannot be attributed to the curriculum update. The joint selector subsequently raised this configuration's probability from 14.29% to 14.68%. The remaining probabilities became 14.22% each. Later blocks are required to assess the effect of this update.

An independent CPU audit recomputed 48 training rewards and 112 development rewards, verified raw-token accounting, task sampling, changed adapter weights, Adam step 3, checkpoint files, and selector probabilities. Both baseline evaluations produced identical saved results on all 56 puzzles. Source commit: ec9f989c829f74c23c8377cdc5b643dfde81ca6e.

The joint arm has reached step 5 and 89,430 completion tokens; its next evaluation is pending. Uniform finished at 4/56 after 132,142 completion tokens. Development data supplies selector feedback, so these scores are not independent test estimates. No final tests were scored. The accepted protocol remains unchanged.
