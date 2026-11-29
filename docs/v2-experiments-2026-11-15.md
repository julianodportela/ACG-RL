# ACG-RL v2 experiment log, November 15, 2026

The [November 28 closeout](../results/v2-completed-2026-11-28/README.md) reconstructs all
24 completed historical runs, including results that were pending when this log was written.

This is a running record of the v2 experiments. It covers why we rebuilt the pipeline, exactly what we ran on the Bouchet cluster, what we have learned so far, and what is still in flight. We first wrote it in the afternoon and updated it in the evening, once the final evaluations of the main Qwen3-1.7B comparison came in. Some runs are still training, so a few sections still say "pending" and we will keep updating them as results land. Every number below comes from files in the [v2 results bundle](../results/v2-2026-11-15/README.md), and every figure is in that bundle's `figures` folder.

All results here are single training runs. The confidence intervals come from a paired bootstrap over evaluation puzzles, so they describe evaluation noise. They do not tell us how much a result would move if we retrained with a different seed. Please keep that in mind when reading the comparisons.

## Why we rebuilt the pipeline

The original project set out to compare curriculum strategies for reinforcement learning on Mastermind style deduction puzzles. The proposal promised an equal budget comparison of four curricula (uniform, scalar, factorized and joint) plus an evaluation on held out combinations of task attributes. The earlier pipeline on `main` was careful but slow. It produced a frozen v3 protocol, a ten update pilot, a fifty update extension and a frozen final test. The effects it could measure were small, partly because each experiment could only afford a few dozen updates on one small model.

So v2 keeps the scientific question and the v3 prompt and scorer, and replaces the machinery around them. Rollouts now come from vLLM with the LoRA adapter hot swapped after every update, which made generation many times faster. The task space grew from a handful of configurations to 42 cells. Every curriculum is driven by the same online signal from the training rollouts, so the arms differ only in how they pool evidence and how they turn it into a sampling distribution. And the budget is defined in sampled tokens, so every arm spends the same compute.

The v2 code lives in new files (`src/acg_rl/v2/` and `scripts/v2_*.py`). We did not edit the v3 modules, because the frozen v3 protocol hash covers their source bytes and editing them would invalidate the frozen v3 data.

## The task space

Each puzzle asks the model to find a secret code from a list of clues. A clue is a guess plus feedback on how many symbols are in the right position (exact) and how many are in the code but in the wrong position (misplaced). Every puzzle has exactly one consistent answer.

A cell is a combination of four attributes.

- Code length, 2, 3 or 4 positions.
- Number of symbols, 3, 4, 5 or 6.
- Whether repeated symbols are allowed (R) or not (N).
- Clue overlap, 0 or 0.8. This is the probability that each position of a new clue guess is copied from the previous guess, so at 0.8 the clues look like a player nudging one guess at a time.

The generator rejection samples informative clues until a single answer remains, with a budget of 12 clues. We dropped cells whose code space has fewer than 9 codes, because they are too small to hold out data cleanly. That leaves 42 cells, named like `L3S5RO8` (length 3, five symbols, repeats allowed, overlap 0.8).

Six cells are never used for training. They are `L2S5NO8`, `L2S6RO0`, `L3S4NO8`, `L3S5RO0`, `L4S4RO8` and `L4S5NO0`. They were chosen so that every attribute value still appears in training, which means each held out cell is a new combination of familiar attribute values. The other 36 cells are the training cells.

The frozen evaluation set (`eval_v1`) has 24 puzzles per cell, 1008 in total, with globally unique puzzle IDs. The training task stream excludes every evaluation puzzle, so no arm ever trains on an evaluation item. We also built a separate extrapolation set (`extrap_v1`) with 10 cells outside the training grid, namely more symbols (7 or 8) and a longer code (length 5). It has 24 puzzles per cell and no overlap with the main evaluation set. The extrapolation evaluations are queued and not reported yet.

## How a training run works

Each training step looks like this.

1. The curriculum picks 16 cells, and the task stream draws a fresh training puzzle for each.
2. vLLM samples 8 completions per prompt with the current adapter at temperature 1.0, with no top p or top k truncation, and a cap of 12,288 completion tokens.
3. Each completion is scored. The reward is 1 if the final answer is exactly right and 0 otherwise. A completion that hits the cap without a valid final answer counts as wrong.
4. The curriculum updates its estimates from the per prompt rewards.
5. The policy takes one gradient step on the groups whose 8 rewards are mixed. Groups where all 8 completions agree carry no learning signal under this objective, so they are skipped. The advantage is the reward minus the group mean, the loss is averaged over tokens, and there is no KL term and no standard deviation scaling, in the style of Dr. GRPO.
6. The new adapter is saved and hot swapped into vLLM for the next step.

The policy is a LoRA adapter with rank 16 and alpha 32 on the attention and MLP projections, trained with AdamW at a learning rate of 2e-5 unless noted, with gradient clipping at 1.0. Each run stops after 100 million sampled completion tokens, which is about 85 steps for Qwen3-1.7B. Because every arm gets the same token budget, an arm that picks harder cells (longer answers) takes fewer steps.

Every 40 steps we run a quick evaluation on the first 8 puzzles of every cell with 2 samples each, at the training cap, using temperature 0.6, top p 0.95 and top k 20. At the end of training we run the full evaluation, all 24 puzzles per cell with 4 samples each and a 16,384 token cap. We also score each completion as if it had been cut off at 4k, 8k and 12k tokens, which lets us separate "the model got more concise" from "the model solves more puzzles". Every evaluation of every arm uses the same puzzles and the same per prompt sampling seeds, which is what makes the paired comparisons possible.

For each base model we also ran a screen, which is the full evaluation applied to the untrained model. The screen is the baseline for every gain we report, and it also tells us the difficulty landscape.

## The curricula

November 28 correction. The score below has the same ordering as the binomial mixed-group
probability for homogeneous puzzle difficulty. For groups of eight, the exact probability is
`1 − p⁸ − (1 − p)⁸`. Variation across puzzles within a cell also changes its expected mixed
rate. The [archived rollout replay](../results/v2-completed-2026-11-28/mixed-groups.md) measures
this distinction.

All the curricula share one signal. After every step they see the binary rewards of every prompt. They keep success counts that slowly forget old evidence (each step multiplies old counts by 0.97), so they can follow a moving frontier. They score each candidate by its learnability, 4p(1 minus p), where p is the estimated success rate. For binary rewards this is proportional to the chance that a group of samples is mixed, which is exactly the chance that it produces a gradient. The sampling distribution is 90 percent a softmax over scores at temperature 0.15 and 10 percent uniform, so nothing is ever starved completely.

What differs is how each curriculum estimates p.

- **uniform** ignores the signal and samples every training cell equally.
- **scalar** puts cells into 6 bins by the log of their code space size and keeps one estimate per bin. This is the classic single difficulty axis.
- **factorized** keeps one estimate per attribute value (for example "length 3" or "repeats allowed") and samples from a product of per attribute distributions. It assumes the attributes act independently.
- **joint** keeps one estimate per cell. It can represent any interaction but has to learn every cell separately.
- **joint_lr** fits a logistic model with main effects plus all pairwise interactions, with a ridge penalty, refit by Newton's method after every step. It shares evidence across cells while still representing interactions.
- **additive_lr** is the same logistic model without the interaction terms. Comparing it with joint_lr isolates the value of the interactions while holding the estimation method fixed.
- **size_lr** is a logistic model on the log code space size plus the attribute main effects. We added it after the landscape analysis showed that this small model fits the base models' difficulty very well.
- **static** is a control that never adapts. It samples by the learnability of the base model's screen accuracy (scored within the training cap). It knows the starting frontier perfectly but cannot follow it as the model improves.

We also ran a few variants. One is joint with DAPO style overlong masking, where completions that hit the cap still count in the group baseline but get no gradient themselves. One is joint_lr with exploration raised to 50 percent, so half its samples are uniform (queued). And we queued copies of the main arms at a learning rate of 1e-4.

## Models

We used Qwen3 at 1.7B, 4B, 8B and 14B, all in thinking mode, with pinned revisions. We also tried Qwen3.5, which uses a hybrid attention design that makes long generations much cheaper. Qwen3.5 ships as a multimodal checkpoint, so we converted it to a plain text only causal LM (`scripts/v2_text_only.py`). That way both the trainer and vLLM load it the same way and the LoRA module names agree. Qwen3.5 opens the thinking block inside the prompt, so the scorer now prepends whatever the chat template already wrote for the assistant turn before applying the v3 rules. That change is a no op for Qwen3.

Qwen3.5 also needed its own evaluation sampling settings, which its model card recommends for thinking mode (temperature 1.0, top p 0.95, top k 20, presence penalty 1.5). Training rollouts still use plain temperature 1.0 sampling with no penalty, so the loss stays on policy. Comparisons are only ever made within a model family, so the different evaluation settings do not mix.

## Compute and how the jobs ran

Everything ran on Yale's Bouchet cluster under the `pi_jks79` account, and we never used a priority partition. Training used B200, H200 and H100 nodes, screens used the RTX Pro 6000 nodes when they were free, and the two GPU development partition gave us a fast lane for six hour blocks. Each training run colocates vLLM and the trainer on one GPU, with vLLM taking 55 to 60 percent of the memory.

A few practical things made this work. The GPU nodes have no CUDA compiler, so vLLM runs with the FlashAttention backend and the FlashInfer sampler turned off. Compile caches live on node local disk, because a shared cache on NFS caused stale file handle errors. Jobs check the Slurm deadline before every step and every evaluation chunk, checkpoint cleanly before the time limit, and requeue themselves, so long runs continue without anyone resubmitting them. Final evaluations are written in chunks, so a requeue resumes where it stopped. Each job copies the current code into its run folder when it starts, along with the git commit and diff, so every result records exactly what code produced it.

We hit the per user caps (6 running jobs each on B200 and H200) for most of the day, so the queue was the main constraint on how many experiments we could run at once.

## What we ran

These were the runs as of the evening update. "Done" means the run used its full 100 million token budget and finished its final evaluation.

| Model | Curriculum | LR | Tokens so far | Status |
|---|---|---|---|---|
| Qwen3-1.7B | uniform | 2e-5 | 101M | done |
| Qwen3-1.7B | scalar | 2e-5 | 101M | done |
| Qwen3-1.7B | factorized | 2e-5 | 100M | done |
| Qwen3-1.7B | joint | 2e-5 | 100M | done |
| Qwen3-1.7B | joint_lr | 2e-5 | 100M | done |
| Qwen3-1.7B | joint with overlong masking | 2e-5 | 100M | done |
| Qwen3-1.7B | static | 2e-5 | 79M | training |
| Qwen3-1.7B | additive_lr | 2e-5 | 74M | training |
| Qwen3-1.7B | size_lr | 2e-5 | 74M | training |
| Qwen3-1.7B | joint_lr with 50 percent uniform | 2e-5 | 0 | queued |
| Qwen3-1.7B | joint_lr | 1e-4 | 75M | unstable, see section 9 |
| Qwen3-1.7B | uniform, joint_lr | 5e-5 | 0 | queued |
| Qwen3-4B | uniform | 2e-5 | 93M | training, almost done |
| Qwen3-4B | joint | 2e-5 | 70M | training |
| Qwen3-4B | joint_lr | 2e-5 | 73M | training |
| Qwen3-8B | uniform | 2e-5 | 100M | done |
| Qwen3-8B | joint | 2e-5 | 88M | training, almost done |
| Qwen3-8B | joint_lr | 2e-5 | 64M | training |
| Qwen3-8B | uniform, joint_lr | 5e-5 | 0 | queued |
| Qwen3-14B | uniform | 2e-5 | 30M | stopped after its step 40 eval |
| Qwen3-14B | uniform, joint_lr | 5e-5 | 0 | queued |
| Qwen3.5-4B | uniform | 2e-5 | 66M | training |
| Qwen3.5-4B | joint_lr | 2e-5 | 62M | training |

We also have base model screens for Qwen3-1.7B, 4B and 8B and Qwen3.5-4B. The Qwen3-14B screen is running. We abandoned the Qwen3.5-2B screen for reasons explained below.

## Results so far

### The main result at 1.7B

This is the comparison the project was built for. Each arm trained Qwen3-1.7B for 100 million sampled tokens at a learning rate of 2e-5, and the final evaluation used all 24 puzzles per cell with 4 samples each at a 16k cap. Every difference is paired over the same puzzles and sampling seeds, and the brackets are 95 percent intervals over puzzles. The base model scores 0.447 on the training cells and 0.375 on the held out cells.

| Qwen3-1.7B, final | Training cells | Held out cells | Gain over base, training cells | Gain over base, held out cells | Difference from uniform, training cells | Difference from uniform, held out cells |
|---|---|---|---|---|---|---|
| uniform | 0.559 | 0.528 | +0.112 [+0.095, +0.129] | +0.153 [+0.108, +0.198] | | |
| joint_lr | 0.552 | 0.516 | +0.105 [+0.087, +0.123] | +0.141 [+0.095, +0.184] | -0.007 [-0.024, +0.010] | -0.012 [-0.059, +0.033] |
| scalar | 0.526 | 0.477 | +0.079 [+0.060, +0.096] | +0.102 [+0.050, +0.153] | -0.034 [-0.051, -0.016] | -0.050 [-0.095, -0.007] |
| joint | 0.513 | 0.470 | +0.066 [+0.048, +0.084] | +0.095 [+0.056, +0.135] | -0.046 [-0.064, -0.029] | -0.057 [-0.101, -0.012] |
| factorized | 0.499 | 0.472 | +0.052 [+0.035, +0.069] | +0.097 [+0.050, +0.146] | -0.060 [-0.077, -0.043] | -0.056 [-0.097, -0.012] |
| joint with overlong masking | 0.356 | 0.325 | -0.091 [-0.110, -0.072] | -0.050 [-0.090, -0.009] | -0.203 [-0.222, -0.184] | -0.203 [-0.250, -0.156] |

Every normal arm learned something real, and every one of them generalized to the six held out combinations it never trained on, with held out gains of 0.10 to 0.15. But at this model size no curriculum beat uniform sampling. Uniform is the best arm on both the training and the held out cells. Joint_lr is statistically tied with it, and scalar, joint and factorized are all significantly worse. So for Qwen3-1.7B, where 32 of the 42 cells are learnable for the base model, the extra informative groups the curricula produce (section 4) did not turn into better accuracy.

The way a curriculum pools its evidence still matters a lot. Among the four adaptive arms the ranking is joint_lr, then scalar, then joint, then factorized, and joint_lr beats joint by +0.039 [+0.021, +0.056] and factorized by about 0.05 on the training cells. That ordering lines up with how well each difficulty model predicted the real rollouts (section 3). Joint_lr is the only curriculum that kept up with uniform.

The gains are not just the model getting shorter. Uniform's gain over base is +0.076 within 8k tokens, +0.109 within 12k and +0.112 at the full 16k, and joint_lr's grows from +0.033 within 8k to +0.105 at 16k, so the trained models solve more puzzles when they are allowed to reason, rather than solving the same puzzles faster. Split by the base model's difficulty, uniform gained +0.126 on the cells that were learnable for the base model and +0.064 on the hard ones, the largest gains of any arm in both groups.

We also evaluated the trained models on the extrapolation set, which has cells outside the training grid (7 or 8 symbols, or length 5). The base model scores 0.253 there. The uniform model scores 0.341 and the scalar model 0.308, so training transfers to bigger puzzles than any it saw, and uniform again transfers best. The other arms' extrapolation evaluations were still running at this update.

### 1. Difficulty depends on combinations of attributes

The first question is whether the difficulty landscape even has the kind of structure a joint curriculum is supposed to exploit. If difficulty were just a sum of per attribute effects, a factorized curriculum would lose nothing. To test this we fit nested logistic models to the screen results at the puzzle level (k correct out of 4 samples per puzzle). Samples of the same puzzle are correlated and puzzles vary within a cell, so we estimated the extra dispersion from the full per cell model and compared models with quasi binomial F tests. We also report a quasi AIC so models that are not nested can be compared.

The models range from one difficulty axis (log code space size) through attribute main effects (the factorized view), size plus main effects, main effects plus all pairwise interactions (the joint_lr view), and finally one parameter per cell (the tabular joint view). One subtlety matters a lot here. Code space size is itself an interaction between length and symbols (with repeats allowed it grows like the number of symbols raised to the length), so the size model is not a special case of the main effects model.

| Base model | Dispersion | Best model by quasi AIC | Adding size to main effects | Pairwise beyond size and main effects | Left over beyond pairwise and size | Trivial / learnable / hard cells |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 1.40 | size plus main effects | F = 131, p = 1.5e-28 | F = 1.43, p = 0.12 | p = 0.06 | 0 / 32 / 10 |
| Qwen3-4B | 1.22 | pairwise plus size | F = 68, p = 5.2e-16 | F = 3.52, p = 3.3e-6 | p = 0.84 | 21 / 21 / 0 |
| Qwen3-8B | 1.08 | pairwise plus size | F = 21, p = 5.0e-6 | F = 3.81, p = 6.4e-7 | p = 1.00 | 26 / 16 / 0 |
| Qwen3.5-4B | 1.67 | pairwise plus size | F = 64, p = 3.1e-15 | F = 2.48, p = 1.0e-3 | p = 0.69 | 4 / 30 / 8 |

Here "trivial" means a base accuracy above 0.9, "hard" means below 0.15, and "learnable" is everything in between.

Three things stand out. First, for every model, the per attribute view is badly mis-specified. Adding code space size to the main effects is a large and highly significant improvement each time, because the dominant interaction is between length and symbols through the size of the search space. For Qwen3-1.7B the main effects model is even worse than the size model alone, despite having four times as many parameters. Second, beyond size and main effects, pairwise interactions matter for three of the four models (all except Qwen3-1.7B), mostly involving repeats and overlap. Third, nothing systematic is left once pairwise terms and size are in the model. So the structure is real, it is mostly captured by pairwise terms plus a size axis, and the exact shape depends on the model.

The landscape also shows how the frontier moves with model size. Qwen3-1.7B finds 32 of 42 cells learnable and none trivial. Qwen3-8B already solves 26 cells almost perfectly, so its frontier has moved to length 3 with repeats and to length 4. You can see this directly in the landscape figures.

### 2. In simulation, interaction aware curricula find the frontier almost as well as an oracle

Before looking at training outcomes, we wanted to know how well each curriculum can find the learnable cells when the landscape is known and does not move. We simulated every curriculum against each screen's per cell success rates (within the 12k training cap), with 16 prompts and 8 samples per step for 90 steps, repeated 40 times. The table shows the expected fraction of informative groups (groups with mixed rewards) averaged over the 90 steps.

| Curriculum | Qwen3-1.7B | Qwen3-4B | Qwen3-8B | Qwen3.5-4B |
|---|---|---|---|---|
| static (oracle rates) | 0.934 | 0.911 | 0.908 | 0.937 |
| size_lr | 0.926 | 0.888 | 0.896 | 0.926 |
| joint_lr | 0.925 | 0.881 | 0.868 | 0.927 |
| joint | 0.915 | 0.880 | 0.870 | 0.914 |
| additive_lr | 0.904 | 0.873 | 0.879 | 0.914 |
| scalar | 0.917 | 0.839 | 0.855 | 0.911 |
| factorized | 0.848 | 0.851 | 0.874 | 0.912 |
| uniform | 0.735 | 0.561 | 0.474 | 0.653 |

Uniform gets worse as the model gets stronger, because more and more of its samples land on cells the model already solves. The pooled logistic curricula stay within about one to four percentage points of the oracle on every landscape, and size_lr is the most consistent. The tabular joint curriculum gets there too but more slowly, because it has to see every cell separately. In the step by step curves it is around 0.87 at step 5 on the 1.7B landscape while joint_lr and size_lr are already above 0.91. The single axis scalar curriculum is near the top for Qwen3-1.7B but drops for Qwen3-4B and 8B, where code space size alone no longer tracks the frontier. Factorized is capped by its product form, which cannot express the length by symbols interaction.

### 3. One step ahead prediction on the real rollouts

The simulation assumes a fixed landscape, but the real one moves as the model learns. So we also replayed the actual training rollouts in order. Before each step, every curriculum's model (fitted only on earlier steps, with its forgetting) predicted the success rate of each prompt's cell, and we scored those predictions against what actually happened. Lower log loss means a better difficulty model.

| Difficulty model | Replay of the uniform run (79 steps) |
|---|---|
| size_lr | 0.4745 |
| joint_lr | 0.4804 |
| scalar | 0.4838 |
| joint | 0.4875 |
| additive_lr | 0.4916 |
| factorized | 0.6071 |

The ranking is the same in the replays of the joint, joint_lr, scalar and factorized runs. Size_lr and joint_lr predict best, the per attribute model is far behind, and the tabular model pays for having to learn each cell separately. Early in a run the simple scalar model actually predicts best, because it has so few parameters to learn, but it is overtaken as evidence accumulates.

### 4. Curricula produce many more informative groups, and the gap grows with model size

In real training the picture matches the simulation. The informative rate below is the fraction of prompts whose 8 samples were neither all right nor all wrong, averaged over each run so far.

| Model | uniform | joint | joint_lr | Other curricula |
|---|---|---|---|---|
| Qwen3-1.7B | 0.62 | 0.77 | 0.80 | scalar 0.78, factorized 0.76, static 0.81, size_lr 0.77, additive_lr 0.76 |
| Qwen3-4B | 0.39 | 0.68 | 0.66 | |
| Qwen3-8B | 0.34 | 0.68 | 0.66 | |
| Qwen3-14B | 0.29 | | | joint_lr queued |

At 1.7B, about 82 percent of the tokens joint_lr sampled ended up receiving a gradient, against 63 percent for uniform. At 8B and 14B, uniform frequently had only 2 to 5 informative groups out of 16 in a step, so most of its compute did nothing for learning.

### 5. Held out accuracy during training, and a surprise

This is where the story stops being simple. More informative groups per token sounds like it should mean faster learning. The in training evaluations do not show that, at least not at 1.7B. All numbers below are macro accuracy across cells within the 12k training cap, and each difference is paired over the same puzzles and sampling seeds. The base model is scored the same way. Brackets are 95 percent intervals over puzzles.

| Qwen3-1.7B, step 40 | Training cells | Held out cells | Gain over base, training cells | Difference from uniform, training cells |
|---|---|---|---|---|
| base model | 0.402 | 0.365 | | |
| uniform | 0.467 | 0.417 | +0.065 [+0.030, +0.101] | |
| scalar | 0.448 | 0.375 | +0.046 [+0.016, +0.077] | -0.019 [-0.054, +0.017] |
| static | 0.441 | 0.396 | +0.039 [+0.003, +0.076] | -0.026 [-0.066, +0.012] |
| factorized | 0.432 | 0.354 | +0.030 [-0.003, +0.064] | -0.035 [-0.075, +0.005] |
| joint_lr | 0.422 | 0.406 | +0.020 [-0.015, +0.056] | -0.045 [-0.083, -0.010] |
| joint | 0.417 | 0.365 | +0.015 [-0.018, +0.049] | -0.050 [-0.090, -0.012] |
| joint with overlong masking | 0.396 | 0.396 | -0.006 [-0.046, +0.035] | -0.071 [-0.115, -0.030] |

At step 40, uniform had improved the most, and the two joint curricula were significantly behind it on the training cells. Even the static oracle, which knows the starting frontier exactly, was not better than uniform. The held out cells point the same way but only six cells are held out, so those intervals are wide and we do not lean on them.

By step 80 every curriculum had a solid gain. Uniform reached 0.493 on the training cells (+0.091 over base), scalar 0.488 (+0.086), factorized and joint_lr 0.464 (+0.062), and joint 0.455 (+0.053), all with intervals well clear of zero. The final evaluations at the top of this section confirmed the step 40 picture with much tighter intervals, with the one change that joint_lr caught up with uniform once it was allowed 16k tokens.

The larger models tell a different story at the same learning rate.

| Step 40, gain over base on training cells | uniform | joint | joint_lr |
|---|---|---|---|
| Qwen3-4B | +0.011 [-0.016, +0.040] | +0.034 [+0.007, +0.062] | +0.022 [-0.005, +0.050] |
| Qwen3-8B | -0.015 [-0.043, +0.014] | +0.008 [-0.020, +0.036] | +0.006 [-0.017, +0.030] |

At 4B the joint curriculum shows a significant gain at step 40 where uniform shows none, and on the cells that were learnable for the base model the joint gain is +0.052 [+0.002, +0.102]. The direct difference between joint and uniform is +0.023 and not significant. Uniform at 4B caught up later, reaching +0.032 on the training cells and +0.068 on the held out cells by step 80. At 8B no arm had moved by step 40, and uniform was still at the base level at step 80. By the end of training, though, uniform at 8B did improve. Its final evaluation gains +0.021 [+0.010, +0.033] on the training cells and +0.033 [+0.007, +0.059] on the held out cells, and all of that gain is on the cells that were learnable for the base model (+0.060 [+0.032, +0.088]), since the trivial cells stay at 0.98.

Our working hypothesis is a crossover. When most of the task distribution is still learnable for the model, as for Qwen3-1.7B, uniform's broad coverage is at least as good as targeting, which is exactly what the final 1.7B comparison showed. When most of the distribution is already solved, as for 4B and up, targeting might start to pay off. The final evaluations of the 4B and 8B curricula and the 5e-5 runs will confirm or kill the second half of that idea.

### 6. Where the gains land

To understand the 1.7B result we split each arm's step 40 gain by the base model's difficulty and looked at where each arm spent its samples.

| Qwen3-1.7B, step 40 | Easy cells (base above 0.7) | Middle cells | Hard cells (base below 0.25) |
|---|---|---|---|
| uniform, gain and share of samples | +0.066, 28 percent | +0.085, 40 percent | +0.042, 31 percent |
| scalar | +0.034, 21 percent | +0.080, 68 percent | +0.016, 10 percent |
| factorized | +0.016, 27 percent | +0.054, 55 percent | +0.016, 19 percent |
| joint | -0.003, 29 percent | +0.036, 60 percent | +0.005, 10 percent |
| joint_lr | +0.009, 30 percent | +0.067, 60 percent | -0.026, 10 percent |

The curricula put 55 to 68 percent of their samples on the middle cells, as designed. But uniform improved the middle cells just as much with only 40 percent of its samples there, and it also improved the easy and hard cells. So whatever the model is learning at this stage transfers across cells, and the lopsided groups on easy and hard cells (for example 7 right out of 8, where the one long failure gets a strong negative push) seem to be useful too. We first suspected part of this was about length, since uniform's step 40 evaluations were capped least often (49 percent against 51 to 52 percent for the joint curricula) and at a 12k cap concision directly turns into accuracy. The final evaluations rule that out as the main story. At the full 16k budget uniform's lead over joint, scalar and factorized is about as large as it was within 12k (0.03 to 0.06 in both cases), and uniform still has the largest gains on both the learnable and the hard cells.

This is what motivated the queued joint_lr run with 50 percent uniform mixing. If coverage is what matters, that run should keep most of the efficiency of the curriculum and match uniform's generalization.

### 7. Not penalizing truncation backfires at this budget

November 28 correction. The final masked tabular joint run scored 187/576 on the six held-out
cells. The unmasked tabular joint run scored 271/576, a gap of 14.58 percentage points.
The 20.31-point gap uses uniform sampling (304/576) as the reference.

The joint run with overlong masking is a clean ablation. Masking means a completion that runs out of tokens still counts toward the group baseline but gets no gradient of its own, so the model is never pushed away from rambling. Its capped fraction went from about 0.30 at step 20 to 0.70 at step 40 and was still 0.73 at step 60, while the unmasked arms sat between 0.35 and 0.45. Its step 40 evaluation was the worst of any arm (0.396 on training cells, no gain over base). Its final evaluation is clearly worse than the untrained model, 0.356 on the training cells (-0.091 against base) and 0.325 on the held out cells (-0.050), and 20 points behind the same curriculum without masking. Its answers average about 13.8k tokens, 57 percent of them run into the 16k cap, and within 8k tokens it solves only 0.119 of the training cell puzzles against 0.272 for the base model. With a 12k training cap, counting a truncated answer as wrong is what keeps the length under control.

### 8. Qwen3.5

Qwen3.5-2B could not be used in thinking mode. Under the same evaluation settings as Qwen3 it solved only 1 to 6 percent of the easiest cells, and 94 to 99 percent of its samples ran into the 16k cap, mostly in repetition loops. When it did finish, it was right 95 percent of the time. Under its recommended settings it stopped looping word for word but kept re-deriving the feedback rules without ever settling, and still solved almost nothing. Its model card warns about exactly this. We stopped that screen.

Qwen3.5-4B behaves much better but is very verbose. Its base accuracy is 0.532 within 16k tokens but only 0.267 within 12k, 0.048 within 8k and essentially zero within 4k. RL changed that fast. At the first step of training 94 percent of its rollouts hit the 12k cap. By step 20 joint_lr was down to 5 percent capped with a training reward of 0.95, while uniform was at 40 percent capped and 0.60 reward, and uniform caught up to 17 percent capped by step 30. At step 40 the joint_lr run solves 0.894 of the training cell puzzles and 0.865 of the held out ones within the 12k cap, against 0.28 or so for the base model under the same cap and settings. That is a gain of about 0.62 on the training cells with a tight interval, and it is higher than the base model manages even with 16k tokens. The uniform run reached exactly the same place. At step 40 it also solves 0.894 of the training cell puzzles and 0.854 of the held out ones, and the paired difference between the two arms is 0.000 [-0.023, +0.023] on the training cells and +0.010 [-0.021, +0.042] on the held out cells. So in this regime, where the model mainly has to learn to stop overthinking, the curriculum got there first in training reward and capping, but uniform caught up completely within 40 updates. We do not have a held out evaluation earlier than step 40, so we cannot say how big the head start was on held out puzzles.

### 9. Learning rate, too low for the bigger models and 1e-4 is unstable

At 2e-5, Qwen3-4B and 8B barely moved in their first 40 updates. With only about 85 to 110 updates in a 100 million token budget, the adapter changes very little at that rate. So we tried 1e-4, starting with joint_lr at 1.7B, and queued 1e-4 copies of the five core 1.7B curricula and of uniform against joint_lr at 8B and 14B.

The 1e-4 run tracked the 2e-5 run closely for about 15 steps and then drifted. Its capped fraction went from 0.32 to 0.71 by step 35, the average answer grew from 8.7k to 11.5k tokens, and the training reward fell from 0.59 to 0.26, while the 2e-5 run stayed flat at about 0.36 capped and 9k tokens over the same steps. The long answers are not degenerate loops. Their text is about as varied as normal reasoning, and when we read them the model has usually found the answer and then keeps re-checking every clue until it runs out of tokens. So the bigger steps over-reinforced a double checking habit that the cap then punishes. Its step 40 evaluation was well below the base model (0.332 on the training cells and 0.281 on the held out cells, with 64 percent capped). It partly recovered afterwards, back to 29 percent capped at step 50, so it oscillates rather than collapsing for good, but that is not something we want to build the larger runs on.

We cancelled all the queued 1e-4 runs and replaced them with 5e-5, which sits between the stable 2e-5 and the unstable 1e-4. The 5e-5 set is uniform and joint_lr at 1.7B, 8B and 14B. The 1.7B pair goes first as a stability check, and if it drifts the same way we will stop the bigger runs before they start. We stopped the 2e-5 run at 14B after its step 40 evaluation, since a higher learning rate is a better use of that compute.

## What is still running and what we expect

- The static, additive_lr and size_lr runs at 1.7B are about three quarters through. Together with joint_lr they answer two specific questions, whether adapting to the moving frontier matters (static versus the adaptive arms) and whether interaction terms matter at a fixed estimator (additive_lr versus joint_lr).
- The joint_lr run with 50 percent uniform mixing tests whether adding coverage to the best curriculum lets it beat uniform.
- The 5e-5 runs will show whether a learning rate that moves the model further changes the ranking of the curricula.
- The 4B and 8B curricula at 2e-5 and the 8B and 14B pairs at 5e-5 test the second half of the crossover idea from section 5.
- The extrapolation evaluations for the remaining 1.7B arms, and then for 4B and 8B, are running on the development partition.
- The Qwen3.5-4B pair finishes its 100 million tokens overnight.

## Caveats

- Every run is a single seed. The intervals cover evaluation noise only, so a difference between two arms that is significant here could still shrink or grow with another seed.
- The in training evaluations are small (8 puzzles and 2 samples per cell) and capped at 12k. The final evaluations are the ones to trust.
- Training samples at temperature 1.0 while evaluation samples at 0.6 (Qwen3) or at Qwen3.5's own settings. Gains are always measured against the same model's screen under the same settings.
- The budget equalizes sampled completion tokens, not wall clock time or GPU type. Runs on different GPU types differ only in speed.
- The extrapolation results so far cover only the base model, uniform and scalar at 1.7B, and the 14B screen is not analyzed yet.

## How to inspect or reproduce

The bundle in `results/v2-2026-11-15` has every run's config, training log, Slurm logs, code provenance, evaluation summaries, and compact per sample tables for every rollout and every evaluation (without the completion text). That is enough to rerun every analysis in this document. The LoRA checkpoints, final adapters and full completion texts stay on the cluster scratch space under `acg-v2/runs`, because they are several gigabytes.

The main scripts are these.

- `scripts/v2_make_space.py` builds the task grid and frozen evaluation sets.
- `scripts/v2_train.py` runs one training arm (the curriculum is set with `--arm`).
- `scripts/v2_eval.py` evaluates a base model or an adapter, and `scripts/v2_eval_adapters.py` evaluates many adapters with one vLLM engine.
- `scripts/v2_launch.py` submits jobs, refuses priority partitions and records every submission in `jobs.tsv`.
- `scripts/v2_report.py`, `scripts/v2_periodic.py`, `scripts/v2_landscape.py`, `scripts/v2_selector_sim.py` and `scripts/v2_figures.py` produce every table and figure above.
- `scripts/v2_export.py` rebuilds the results bundle.

A typical training arm looks like the command below, run inside a Slurm job through the launcher.

```bash
python scripts/v2_train.py --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --arm joint_lr --eval-set eval_v1.jsonl --ood-cells L2S5NO8 L2S6RO0 L3S4NO8 L3S5RO0 L4S4RO8 L4S5NO0 \
  --token-budget 100000000 --cap 12288 --prompts-per-step 16 --group 8 --lr 2e-5 --vllm-mem 0.6 \
  --out runs/v2-1.7b-joint_lr
```

The CPU tests for the v2 code are in `tests/test_v2_core.py`. They check that the focus prompts are byte identical to v3, the scorer rules, the task grid, that evaluation puzzles never appear in training, and that every curriculum returns a valid distribution and concentrates on learnable cells in a synthetic landscape.
