# Learning What to Learn: Adaptive Curriculum Generation for LLM Reinforcement Learning

Yagiz Devre* (yagiz.devre@yale.edu), Can Erol* (can.erol@yale.edu), Juliano Dantas Portela* (juliano.portela@yale.edu), Eric Yoon* (eric.yoon@yale.edu)

*Equal contribution

## Abstract

Prior reinforcement learning results such as GRPO  have been shown to speed up convergence of language model posttraining. While GRPO and related techniques focus on _weighting_ problems in a fixed dataset, a less-explored area of research concerns data _selection_ at training time. We present Adaptive Curriculum Generation (ACG), a mechanism to dynamically select training problems, capturing the non-linear and multi-dimensional properties of problem difficulty. When using ACG on a toy "Mastermind" example, we observed a 5% increase in solve rate on hard problems with a Qwen3-14B [https://arxiv.org/abs/2505.09388]; this result held when ACG was applied to real-world dataset selection, maintaining a 5% improvement.

## Introduction

Reinforcement learning is one technique applied to the post-training of language models [https://arxiv.org/abs/2303.08774, https://arxiv.org/abs/2501.12948]. In particular, Group Relative Policy Optimization (GRPO) [https://arxiv.org/abs/2402.03300] and related techniques [https://arxiv.org/abs/2507.18071, https://arxiv.org/abs/2503.20783] are used to weight problems and have been shown to speed up convergence. GRPO weightings roughly represent the "difficulty" of a problem, relative to the model's current performance; problems for which the model shows consistent failure are weighted less heavily in the reward function, magnifying the reward function's signal in its regions of highest sensitivity.

Naturally, with problem weighting being a scalar, GRPO assumes difficulty is one-dimensional. A problem is either difficult or easy, with no further granularity. We believe this assumption to be incorrect; we hypothesize that training problems have many different axes of difficulty, with **non-linearities** between them. For example, a SWE-Bench [https://arxiv.org/abs/2310.06770] task could be measured with axes including _codebase size (LOCs)_, _programming language complexity_, and _bug compelxity_; a non-linearity could include "The model finds SWE tasks hard only if they are in a complex programming lanugage _and_ the codebase is very large."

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

