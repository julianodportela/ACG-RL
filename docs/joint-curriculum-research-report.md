# When did joint curriculum selection help?

ACG-RL team report · November 30, 2026 · Yagiz Devre with Codex

The clearest win came on puzzles outside the training grid. At the same training-token budget, the 14B joint curriculum produced **42 more correct answers than uniform on the first training seed and 48 more on the second**, out of 960 attempts each time. The primary test gave a more qualified answer. On fresh puzzles from the held-out configurations, the apparent difference between how 14B and 8B responded to the curriculum shrank from **5.21 to 0.87 percentage points** when we trained again. [Final results](../results/v2-transfer-2026-11-28/final/primary/results.md)

## What we built on the two branches

On **`research/acg-v2`**, we kept the team’s v3 prompt and scoring rules and moved rollout generation to vLLM, updating the LoRA adapter after each training step. We varied code length, alphabet size, symbol repetition and clue overlap to get 42 configurations. We trained on 36 and reserved six combinations of familiar attributes. Uniform sampling gave each training configuration the same chance. We also tried a single difficulty score, selecting features independently, tracking each configuration separately, and a joint logistic model that shared evidence across pairs of features. [Training pipeline and experiment log](v2-experiments-2026-11-15.md)

The joint model learned from the solver’s eight attempts on each training puzzle. It favored configurations where it expected both correct and incorrect answers, giving GRPO a reward difference to learn from. At 14B, 62% of joint training groups had mixed outcomes, compared with 25% under uniform. On the original held-out panel at learning rate 5×10⁻⁵, joint beat uniform **571 to 551** at 14B. At 8B it trailed **515 to 544**, out of 576 attempts. Across the wider sweep, uniform was competitive at 1.7B, won the matched Qwen3-4B comparison, and finished one answer behind joint on Qwen3.5-4B. The archive covers 24 completed runs, two partial runs and nine submissions with no recorded training steps. [Original scores and training costs](../results/v2-completed-2026-11-28/README.md)

On **`research/acg-transfer`**, we separated two questions. Would the *same weights* preserve the pattern on fresh puzzles? Would *newly trained weights* preserve it on a second seed? We froze the test panels, evaluated the saved models alongside their untrained bases, retrained both curricula at 8B and 14B, and added two experiments on how the selector chooses practice. The rerun assigned a generation seed to each prompt to support reproducible restarts. The original runs seeded the generation engine. We also checked that the checkpoint experiments restored the parent’s optimizer. [Study design](../results/v2-transfer-2026-11-28/README.md) · [Optimizer checks](../results/v2-transfer-2026-11-28/optimizer-continuity.json)

## What repeated when we trained again

The **primary test** used 144 fresh puzzles in the six held-out configurations. The **secondary test** used 240 previously defined puzzles in ten configurations with longer codes or larger alphabets than the training grid. Each policy got four attempts per puzzle at a 16,384-token answer limit. The table gives correct answers in **joint / uniform** order. Intervals come from 4,000 paired resamples of puzzles within configurations and describe uncertainty for the trained models. [Frozen panels](../results/v2-transfer-2026-11-28/panels/design.json) · [Full comparisons](../results/v2-transfer-2026-11-28/final/primary/results.md)

| Test set | Model | Seed 0, joint / uniform | Seed 1, joint / uniform | Seed 1 gain in points [95% interval] |
| --- | --- | ---: | ---: | ---: |
| Fresh, 576 attempts | 8B | 524 / 543 | 535 / 532 | +0.52 [−2.08, +3.12] |
| Fresh, 576 attempts | 14B | 570 / 559 | 565 / 557 | +1.39 [−0.17, +2.96] |
| Outside grid, 960 attempts | 8B | 810 / 813 | 806 / 805 | +0.10 [−2.50, +2.71] |
| Outside grid, 960 attempts | 14B | 918 / 876 | 899 / 851 | +5.00 [+2.71, +7.29] |

We specified the primary comparison as the 14B gain from joint training minus the 8B gain. On fresh puzzles it was **+5.21 points** [1.91, 8.85] for the saved weights and **+0.87** [−1.91, 3.82] after retraining. The original 8B disadvantage disappeared. Outside the grid, the 14B gain itself was **+4.38 points** [2.19, 6.56] and **+5.00** [2.71, 7.29] on the two seeds. Both saved curricula also beat their own untrained base on both panels. [Paired estimates](../results/v2-transfer-2026-11-28/final/primary/results.md) · [Untrained controls](../results/v2-transfer-2026-11-28/saved-transfer/results.md)

The budget matched sampled training tokens. On the second seed at 14B, joint used 100.39M tokens, took 85 optimizer updates and spent 20.81 hours generating and optimizing. Uniform used 100.72M tokens, took 137 updates and spent 15.28 hours on the same two operations. Both ran on H200s. The accuracy gain therefore came with more GPU time in this comparison. [Training and hardware records](../results/v2-transfer-2026-11-28/final/primary/results.json)

**Finishing within the answer limit mattered.** On fresh puzzles, 29 of the 30 net correct answers behind the seed-0 size difference were accounted for by changes in how often the models reached 16,384 tokens without giving a readable answer. We let those same generations continue to 24,576 tokens. Of 83 unfinished answers, 16 became correct, 56 ended wrong and 11 still timed out. At the longer limit the out-of-grid size difference fell to +1.25 points [−1.98, 4.69]. We tested that longer limit only on the saved weights. [Budget and outcome analysis](../results/v2-transfer-2026-11-28/README.md)

## Which kinds of practice helped?

**A better forecast led to a weaker 8B solver.** Across 7,152 historical groups, directly predicting whether eight attempts would include both a success and a failure gave a Brier score of 0.1462. Per-configuration counts scored 0.1524 and the forecast based on average success scored 0.1803 (lower is better). We then trained an 8B model using the direct forecast to choose its puzzles. On fresh puzzles it scored **495/576**, behind joint at **535** and uniform at **532**. Its gap to joint was −6.94 points [−10.24, −3.82]. Outside the grid the counts were 764, 806 and 805 out of 960. This was one matched training seed. [Forecast replay](../results/v2-completed-2026-11-28/mixed-groups.md) · [Prospective 8B comparison](../results/v2-transfer-2026-11-28/final/direct/results.md)

**Middle-difficulty practice showed no clear advantage at 1.7B.** We copied the same parent weights and AdamW state, then spent about 8M additional tokens per copy on easy, middle or hard configurations. The parent scored **164/288** on development puzzles. Easy, middle and hard practice scored **147, 151 and 162** on seed 11 and **155, 151 and 163** on seed 29. The middle group’s gain relative to the average of easy and hard was −0.15 [−0.86, +0.54] and −0.35 [−1.04, +0.39] percentage points per million training tokens. Both rounds started from one parent. [Checkpoint results](../results/v2-transfer-2026-11-28/final/primary/results.md#checkpoint-interventions)

## Evidence and scope

We rescored all 96,768 original final answers from their text and recovered the archived scores exactly. The 17,852 distinct logged training IDs were disjoint from the 1,248 original evaluation IDs. A fresh ID can still disguise a familiar puzzle structure. After removing puzzles equivalent under symbol or position relabeling, 109 fresh puzzles remained unseen by all four saved policies. Their seed-0 size difference was +4.95 points [1.62, 8.45]. The study covers one benchmark, two training seeds for the size comparison and one shared out-of-grid panel. [Text audit](../results/v2-completed-2026-11-28/text-rescore.json) · [Structure audit](../results/v2-transfer-2026-11-28/structure-overlap.md) · [Fresh-puzzle sensitivity](../results/v2-transfer-2026-11-28/fresh-saved/README.md)

The follow-up used 14 production GPU jobs. All 17 main evaluations finished, as did the three-way selector comparison, which reused two of the main controls. The compact archives contain scored responses, frozen panels, training records and scheduler accounting. Full response text and loadable adapters are preserved on Bouchet. [Job ledger](../results/v2-transfer-2026-11-28/submissions.json) · [Main archive](../results/v2-transfer-2026-11-28/final/primary/artifacts.tar.gz) · [Selector archive](../results/v2-transfer-2026-11-28/final/direct/artifacts.tar.gz)

Codex assisted with implementation, result checks and drafting. Report preparation used the scientific-writing workflow from Kassis et al. (2026). [Scientific Agent Skills](https://arxiv.org/abs/2609.00065)
