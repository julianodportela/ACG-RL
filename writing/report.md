# Learning What to Learn: Adaptive Curriculum Generation for LLM Reinforcement Learning

Yagiz Devre* (yagiz.devre@yale.edu), Can Erol* (can.erol@yale.edu), Juliano Dantas Portela* (juliano.portela@yale.edu), Eric Yoon* (eric.yoon@yale.edu)

*Equal contribution

## Abstract

Prior reinforcement learning results such as GRPO  have been shown to speed up convergence of language model post-training. While GRPO and related techniques focus on _weighting_ problems in a fixed dataset, a less-explored area of research concerns data _selection_ at training time. We present Adaptive Curriculum Generation (ACG), a mechanism to dynamically select training problems, capturing the non-linear and multi-dimensional properties of problem difficulty. When using ACG on a toy "Mastermind" example, we observed a 5% increase in solve rate with a Qwen3-14B; this result held when ACG was applied to real-world dataset selection, resulting in a 3.5% improvement on select problem sets.

## Introduction

Reinforcement learning is one technique applied to the post-training of language models [https://arxiv.org/abs/2303.08774, https://arxiv.org/abs/2501.12948]. In particular, Group Relative Policy Optimization (GRPO) [https://arxiv.org/abs/2402.03300] and related techniques [https://arxiv.org/abs/2507.18071, https://arxiv.org/abs/2503.20783] are used to weight problems and have been shown to speed up convergence. GRPO weightings roughly represent the "difficulty" of a problem, relative to the model's current performance; problems for which the model shows consistent failure are weighted less heavily in the reward function, magnifying the reward function's signal in its regions of highest sensitivity.

Naturally, with problem weighting being a scalar, GRPO assumes difficulty is one-dimensional. A problem is either difficult or easy, with no further granularity. We believe this assumption to be incorrect; we hypothesize that training problems have many different axes of difficulty, with **non-linearities** between them. For example, a SWE-Bench [https://arxiv.org/abs/2310.06770] task could be measured with axes including _codebase size (LOCs)_, _programming language complexity_, and _bug complexity_; a non-linearity could include "The model finds SWE tasks hard only if they are in a complex programming language _and_ the codebase is very large."

## ACG Mechanism

To incorporate multi-dimensional difficulty signal, we look one step _before_ GRPO: data selection. In a standard GRPO pipeline, post-training examples are filtered by researchers before training starts and thereafter do not change during training time. We propose a dynamic curriculum mechanism, in which RL tasks are selected based on their difficulty on various axes.

A prerequisite of the ACG mechanism is a labeled dataset with many-dimensional difficulty ratings. These ratings may be obtained using heuristics (e.g. codebase size for a SWE-Bench problem) or may be assigned by a trainable model. Each training problem can be represented as having a difficulty mapping $d(k)$, where $d(k)(i)$ is the difficulty in a given dimension. For example, $d(k)(\text{subject}) = \text{algebra}$ or $d(k)(\text{grade}) = \text{9th}$.

---

During training, each problem candidate $k$ from the dataset is assigned a $p(k)$, an estimate of how likely the training harness believes the problem is to be solved. $p(k)$ is built using two components: $p_\text{guess}(k)$, which is computed using the problem's difficulty mapping $d(k)$ and the model's performance on problems with similar difficulty mappings; and the problem's measured performance in past runs.

$$
p(k) = \frac{
    s \cdot p_\text{guess}(k) + \text{succ}(k)
}{
    s + \text{attempts}(k)
}
$$

$\text{succ}(k)$ represents the time-weighted success rate of problem $k$, given by
$$
\text{succ}(k) = \sum_\tau \rho^{t - \tau} \cdot \text{pass?}(k, \tau)
$$
- $\text{pass?}(k, \tau) \in \{0, 1\}$ represents whether the model solved the problem $k$ at timestep $\tau$.
- $t$ is the current training timestep.
- $\rho$ is a decay factor that controls how much more heavily recent runs count.

$\text{attempts}(k)$ is given by
$$
\text{attempts}(k) = \sum_\tau \rho^{t - \tau} \cdot \tau
$$
i.e. the time-weighted number of attempts that were made at problem $k$.

$s$ is a number in $\{0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 16, 64\}$ which varies with the amount of training problems already completed. It controls the influence of $p_\text{guess}$ vs. the past run history.

---

The value $p_\text{guess}(k)$ is a function of the problem's difficulty $d(k)$ and the model's learned _difficulty weights_.

Difficulty axes are not necessarily scalars; they can be discrete or non-numerical, such as `math subject: {geometry, algebra, number theory}`. We define the model's _weight_ for a given difficulty dimension value as $w_{i, j}$, where $i$ is the index of the dimension and $j$ is the index of the value. For example, $w_{\text{subject}:\  \text{algebra}}$.

To capture non-linearities between difficulty axes, we construct an additional pairwise weight matrix with entries $w_{i_0, j_0, i_1, j_1}$. For example, $w_{(\text{subject}:\ \text{algebra}),\ (\text{grade}:\ \text{9th})}$.

$p_\text{guess}$ is given by
$$
\begin{align*}
z(k) &= w_0 + \sum_i w_{i, d(k)(i)} + \sum_{i_0 \times i_1} w_{i_0,\ d(k)(i_0),\ i_1,\ d(k)(i_1)} \\
p_\text{guess}(k) &= \frac{1}{1 + e^{-z(k)}}
\end{align*}
$$

That is, it is the sum of the weights for each specified value in each dimension, plus the sum of the weights for each specified value pair in each pair of dimensions, plus some bias $w_0$.

---

At each training step, $p(k)$ is calculated for every training problem $k$. The problems which achieve the highest value for $p(1-p)$ are chosen, perturbed slightly by random noise and uncertainty of $p$. This expression is generally maximized for $p=0.5$, which leads the algorithm to optimize for problems that are not too difficult but not too easy.

## A Toy Example: Mastermind

To validate our methodology, we implemented an RL pipeline for Mastermind, a game which has many difficulty axes including `sequence length`, `number of hints`, and `alphabet size`. An illustrative example of a mastermind problem follows:
```
A secret code has 3 positions. Each position is one of the letters A, B, C, D, E, and no letter appears twice. For each guess below, you are told how many letters are in the right position and how many are in the code but in the wrong position.

A B C: 0 in the right position, 2 in the wrong position
B C D: 1 in the right position, 1 in the wrong position
E D A: 2 in the right position, 0 in the wrong position

What is the secret code?
```

This Mastermind example allows us to _generate_ problems with an exact specified difficulty configuration, rather than _sampling_ from a training dataset. Four different sizes of Qwen3 [https://arxiv.org/abs/2505.09388] (1.7B, 4B, 8B, and 14B) were trained using (1) standard GRPO and (2) GRPO + ACG using 42 different puzzle configurations.

### Results

Two runs were conducted with Qwen-14B. The model saw a 4.3% increase in solve rate (876 → 917 out of 960) over baseline GRPO during the first run, and a 5.0% increase in solve rate (851 → 899 out of 960) during the second.

Qwen-8B and smaller models did not see significant improvements over baseline. We believe that smaller models did not have the ability to solve our Mastermind problems at all, and this deficiency is not one that could be fixed in post-training.

## Real-Data Pipeline

After our mechanism was validated in the Mastermind toy example, we ran our full data selection pipeline on five different training pools: Hendrycks MATH [https://arxiv.org/abs/2103.03874], DeepScaleR-Preview [https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview], Polaris-53K [https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K], GSM8K [https://huggingface.co/datasets/openai/gsm8k], and MEDQA-USMLE (four options MCQ) [https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options].

The following difficulty dimensions were used:

| Dataset | Difficulty dimensions |
| --- | --- |
| MATH | Subject (7 subjects), level (1–5), answer type, question length, diagram present |
| DeepScaleR | Polaris difficulty score (matched by problem text), answer type, question length |
| Polaris | Polaris difficulty score, answer type, question length |
| GSM8K | Number of calculation steps (1–6+), arithmetic operators used, answer type, question length |
| MedQA-USMLE | USMLE step, question length |

### Results

We saw a mean improvement in solve rate of 1.8%, with a maximum improvement of 3.6% on DeepScaleR with Qwen-1.7B.

These results show that ACG is generalizable to smaller models, supporting our above hypothesis that the failure of ACG with smaller models in Mastermind was due to the problems being too hard. Future work includes post-training larger models on the above real-world datasets.

| Dataset | Model | Setting | GRPO baseline | ACG + GRPO | ACG vs. baseline |
| --- | --- | --- | ---: | ---: | ---: |
| MATH | Qwen3-0.6B | Length penalty on ACG only | 62.6 | 64.5 | +1.9 |
| MATH | Qwen3-1.7B | Learning rate $1 \cdot 10^{-5}$ | 78.2 | 79.5 | +1.3 |
| MATH | Qwen3-1.7B | Learning rate $2 \cdot 10^{-5}$ | 77.5 | 78.9 | +1.5 |
| MATH | Qwen3-1.7B | Length penalty | 76.8 | 78.5 | +1.8 |
| DeepScaleR | Qwen3-0.6B | Default | 27.1 | 30.6 | +3.5 |
| DeepScaleR | Qwen3-0.6B | Learning rate $2 \cdot 10^{-5}$ | 24.6 | 27.8 | +3.2 |
| DeepScaleR | Qwen3-0.6B | 15M-token budget | 26.3 | 29.3 | +3.1 |
| DeepScaleR | Qwen3-1.7B | Length penalty | 41.7 | 45.3 | +3.6 |
| DeepScaleR | Qwen3-1.7B | No length penalty | 47.0 | 43.6 | −3.4 |
| Polaris | Qwen3-0.6B | Length penalty on ACG only | 17.1 | 19.9 | +2.8 |
| GSM8K | Qwen3-0.6B | Default | 74.4 | 74.4 | +0.1 |
| **Mean** | | | | | **+1.8** |

## Concluding Notes

### Code

[Code is available on GitHub](https://github.com/julianodportela/ACG-RL/tree/main).

### Acknowledgements
We utilized the [Bouchet cluster](https://docs.ycrc.yale.edu/clusters/bouchet/), maintained by the Yale Center for Research Computing. 

Thank you to course instructor [Arman Cohan](https://armancohan.com/).
