# ACG-RL v2 experiment log, November 15, 2026

This is a running record of the v2 experiments. It covers why we rebuilt the pipeline, exactly what we ran on the Bouchet cluster, what we have learned so far, and what is still in flight. A lot of runs were still training or in their final evaluation when this was written, so some sections say "pending" and we will update them as results land. Every number below comes from files in the [v2 results bundle](../results/v2-2026-11-15/README.md), and every figure is in that bundle's `figures` folder.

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

At the time of writing, these were the runs. "Final eval" means the run reached its 100 million token budget and is evaluating.

| Model | Curriculum | LR | Tokens so far | Status |
|---|---|---|---|---|
| Qwen3-1.7B | uniform | 2e-5 | 95M | training, almost done |
| Qwen3-1.7B | scalar | 2e-5 | 101M | final eval |
| Qwen3-1.7B | factorized | 2e-5 | 100M | final eval |
| Qwen3-1.7B | joint | 2e-5 | 100M | final eval |
| Qwen3-1.7B | joint_lr | 2e-5 | 100M | final eval |
| Qwen3-1.7B | joint with overlong masking | 2e-5 | 100M | final eval |
| Qwen3-1.7B | static | 2e-5 | 47M | training |
| Qwen3-1.7B | additive_lr | 2e-5 | 49M | training |
| Qwen3-1.7B | size_lr | 2e-5 | 50M | training |
| Qwen3-1.7B | joint_lr with 50 percent uniform | 2e-5 | 0 | queued |
| Qwen3-1.7B | joint_lr | 1e-4 | 26M | training |
| Qwen3-1.7B | uniform, scalar, factorized, joint | 1e-4 | 0 | queued |
| Qwen3-4B | uniform | 2e-5 | 63M | training |
| Qwen3-4B | joint | 2e-5 | 51M | training |
| Qwen3-4B | joint_lr | 2e-5 | 49M | training |
| Qwen3-8B | uniform | 2e-5 | 81M | training |
| Qwen3-8B | joint | 2e-5 | 66M | training |
| Qwen3-8B | joint_lr | 2e-5 | 43M | training |
| Qwen3-8B | uniform, joint_lr | 1e-4 | 0 | queued |
| Qwen3-14B | uniform | 2e-5 | 30M | stopped after its step 40 eval |
| Qwen3-14B | uniform, joint_lr | 1e-4 | 0 | queued |
| Qwen3.5-4B | uniform | 2e-5 | 46M | training |
| Qwen3.5-4B | joint_lr | 2e-5 | 42M | training |

We also have base model screens for Qwen3-1.7B, 4B and 8B and Qwen3.5-4B. The Qwen3-14B screen is running. We abandoned the Qwen3.5-2B screen for reasons explained below.

## Results so far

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

By step 80 every curriculum had caught up to a solid gain. Scalar reached 0.488 on the training cells (+0.086 over base), factorized and joint_lr reached 0.464 (+0.062), and joint reached 0.455 (+0.053), all with intervals well clear of zero. Uniform's step 80 evaluation had not finished when we wrote this. The full final evaluations, with 4.5 times more samples per cell and a 16k cap, are running now and will settle the comparison between arms.

The larger models tell a different story at the same learning rate.

| Step 40, gain over base on training cells | uniform | joint | joint_lr |
|---|---|---|---|
| Qwen3-4B | +0.011 [-0.016, +0.040] | +0.034 [+0.007, +0.062] | +0.022 [-0.005, +0.050] |
| Qwen3-8B | -0.015 [-0.043, +0.014] | +0.008 [-0.020, +0.036] | not yet |

At 4B the joint curriculum shows a significant gain where uniform shows none, and on the cells that were learnable for the base model the joint gain is +0.052 [+0.002, +0.102]. The direct difference between joint and uniform is +0.023 and not significant yet. At 8B neither arm had moved by step 40, and uniform was still at the base level at step 80, although joint was ahead of uniform on the held out cells by +0.073 [+0.000, +0.146]. Our working hypothesis is a crossover. When most of the task distribution is still learnable for the model (Qwen3-1.7B), uniform's broad coverage is at least as good as targeting. When most of it is already solved (4B and up), targeting starts to pay off. The final evaluations and the higher learning rate runs are designed to confirm or kill this.

### 6. Where the gains land

To understand the 1.7B result we split each arm's step 40 gain by the base model's difficulty and looked at where each arm spent its samples.

| Qwen3-1.7B, step 40 | Easy cells (base above 0.7) | Middle cells | Hard cells (base below 0.25) |
|---|---|---|---|
| uniform, gain and share of samples | +0.066, 28 percent | +0.085, 40 percent | +0.042, 31 percent |
| scalar | +0.034, 21 percent | +0.080, 68 percent | +0.016, 10 percent |
| factorized | +0.016, 27 percent | +0.054, 55 percent | +0.016, 19 percent |
| joint | -0.003, 29 percent | +0.036, 60 percent | +0.005, 10 percent |
| joint_lr | +0.009, 30 percent | +0.067, 60 percent | -0.026, 10 percent |

The curricula put 55 to 68 percent of their samples on the middle cells, as designed. But uniform improved the middle cells just as much with only 40 percent of its samples there, and it also improved the easy and hard cells. So whatever the model is learning at this stage transfers across cells, and the lopsided groups on easy and hard cells (for example 7 right out of 8, where the one long failure gets a strong negative push) seem to be useful too. Part of this is about length. Uniform's evaluations were capped least often (49 percent against 51 to 52 percent for the joint curricula), and at a 12k cap concision directly turns into accuracy. The final evaluations at 16k with prefix scoring will tell us how much of the gap is concision and how much is solving ability.

This is what motivated the queued joint_lr run with 50 percent uniform mixing. If coverage is what matters, that run should keep most of the efficiency of the curriculum and match uniform's generalization.

### 7. Not penalizing truncation backfires at this budget

The joint run with overlong masking is a clean ablation. Masking means a completion that runs out of tokens still counts toward the group baseline but gets no gradient of its own, so the model is never pushed away from rambling. Its capped fraction went from about 0.30 at step 20 to 0.70 at step 40 and was still 0.73 at step 60, while the unmasked arms sat between 0.35 and 0.45. Its step 40 evaluation was the worst of any arm (0.396 on training cells, no gain over base), and in its final evaluation it writes about 12.3k tokens per answer on cells where the base model writes about 8.4k. With a 12k cap, counting a truncated answer as wrong is what keeps the length under control.

### 8. Qwen3.5

Qwen3.5-2B could not be used in thinking mode. Under the same evaluation settings as Qwen3 it solved only 1 to 6 percent of the easiest cells, and 94 to 99 percent of its samples ran into the 16k cap, mostly in repetition loops. When it did finish, it was right 95 percent of the time. Under its recommended settings it stopped looping word for word but kept re-deriving the feedback rules without ever settling, and still solved almost nothing. Its model card warns about exactly this. We stopped that screen.

Qwen3.5-4B behaves much better but is very verbose. Its base accuracy is 0.532 within 16k tokens but only 0.267 within 12k, 0.048 within 8k and essentially zero within 4k. RL changed that fast. At the first step of training 94 percent of its rollouts hit the 12k cap. By step 20 joint_lr was down to 5 percent capped with a training reward of 0.95, while uniform was at 40 percent capped and 0.60 reward, and uniform caught up to 17 percent capped by step 30. At step 40 the joint_lr run solves 0.894 of the training cell puzzles and 0.865 of the held out ones within the 12k cap, against 0.28 or so for the base model under the same cap and settings. That is a gain of about 0.62 on the training cells with a tight interval, and it is higher than the base model manages even with 16k tokens. The uniform run's step 40 evaluation was still running when we wrote this. In this regime, where the model mainly has to learn to stop overthinking, the curriculum clearly got there first in training reward and capping. Whether that holds on held out accuracy is the next thing to check.

### 9. The learning rate was too low for the bigger models

At 2e-5, Qwen3-4B and 8B barely moved in their first 40 updates. With only about 85 to 110 updates in a 100 million token budget, the adapter changes very little at that rate. So we queued a second set at 1e-4, covering the five core 1.7B curricula and uniform against joint_lr at 8B and 14B. The first 1e-4 run (joint_lr at 1.7B) has been stable for over 20 steps, with the same gradient norms as the 2e-5 runs and slightly shorter answers. We stopped the 2e-5 run at 14B after its step 40 evaluation, since the higher learning rate is a better use of that compute.

## What is still running and what we expect

- The 1.7B final evaluations are running now. They will give the main equal budget comparison with paired intervals, including the breakdown by token budget.
- The static, additive_lr and size_lr runs at 1.7B are halfway through. Together with joint_lr they answer two specific questions, whether adapting to the moving frontier matters (static versus the adaptive arms) and whether interaction terms matter at a fixed estimator (additive_lr versus joint_lr).
- The 1e-4 runs will show whether a learning rate that actually moves the model changes the ranking of the curricula.
- The 4B and 8B runs at 2e-5 and the 8B and 14B pairs at 1e-4 test the crossover idea from section 5.
- The extrapolation evaluations on cells outside the training grid run after the final evaluations.
- The Qwen3.5-4B pair will tell us whether the curriculum's head start in that sparse signal regime turns into better held out accuracy.

## Caveats

- Every run is a single seed. The intervals cover evaluation noise only, so a difference between two arms that is significant here could still shrink or grow with another seed.
- The in training evaluations are small (8 puzzles and 2 samples per cell) and capped at 12k. The final evaluations are the ones to trust.
- Training samples at temperature 1.0 while evaluation samples at 0.6 (Qwen3) or at Qwen3.5's own settings. Gains are always measured against the same model's screen under the same settings.
- The budget equalizes sampled completion tokens, not wall clock time or GPU type. Runs on different GPU types differ only in speed.
- The extrapolation set and the 14B screen are not analyzed yet.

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
