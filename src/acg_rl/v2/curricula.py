"""Curriculum selectors over task cells, all driven by the same rollout signal.

Every selector sees per-prompt binary rewards from the training rollouts and keeps
exponentially forgetting success counts (so estimates track the moving frontier). They
differ only in how evidence is pooled and how the sampling distribution is parameterized:

  uniform     fixed equal probability over the training cells
  scalar      one estimate per bin of log code-space size (a single difficulty axis)
  factorized  one estimate per attribute value; sampling distribution is a product
  joint       one estimate per full cell (tabular)
  joint_lr    logistic model over attributes with all pairwise interactions (L2-shrunk),
              sharing strength across cells while still representing interactions
  mixed_lr    same feature model fitted to one mixed-group indicator per training puzzle
  additive_lr the same logistic model with main effects only (no interactions): isolates
              the value of the interaction terms at a fixed estimation method
  size_lr     logistic model on log2 code-space size plus attribute main effects: encodes the
              dominant length x symbols interaction through the search-space size with few
              parameters (the best quasi-AIC model of the base models' difficulty landscapes)
  static      control: fixed per-cell success rates (e.g. the base model's screen), never
              updated -- knows the initial frontier but cannot track it

The success-based arms score cells by 4p(1-p). For G independent completions on one puzzle
with success probability p, the mixed-group probability is 1-p**G-(1-p)**G. Puzzles within
a cell can have different success probabilities. mixed_lr models the observed group event.
Sampling distribution = (1 - eps) * softmax(score / tau) + eps * uniform.
"""

import math
import random

from acg_rl.v2.space import ATTRIBUTES, cell_name, code_space_size


def learnability(p: float) -> float:
    return 4.0 * p * (1.0 - p)


def softmax_mix(scores, temperature, exploration):
    peak = max(scores)
    weights = [math.exp((s - peak) / temperature) for s in scores]
    total = sum(weights)
    k = len(scores)
    return [(1 - exploration) * w / total + exploration / k for w in weights]


class _Counts:
    """Exponentially forgetting Beta(prior, prior) posterior counts per key."""

    def __init__(self, decay: float, prior: float):
        self.decay, self.prior = decay, prior
        self.s: dict[str, float] = {}
        self.f: dict[str, float] = {}

    def forget(self):
        for key in self.s:
            self.s[key] *= self.decay
            self.f[key] *= self.decay

    def add(self, key, successes, failures):
        self.s[key] = self.s.get(key, 0.0) + successes
        self.f[key] = self.f.get(key, 0.0) + failures

    def mean(self, key) -> float:
        s, f = self.s.get(key, 0.0), self.f.get(key, 0.0)
        return (s + self.prior) / (s + f + 2 * self.prior)

    def n(self, key) -> float:
        return self.s.get(key, 0.0) + self.f.get(key, 0.0)


def _value(config, attribute):
    return getattr(config, attribute)


def _sigmoid(z: float) -> float:
    z = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting (small dense SPD systems)."""
    n = len(vector)
    a = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        lead = a[col][col]
        if abs(lead) < 1e-12:
            continue
        for r in range(col + 1, n):
            factor = a[r][col] / lead
            if factor:
                row, top = a[r], a[col]
                for c in range(col, n + 1):
                    row[c] -= factor * top[c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        lead = a[r][r]
        x[r] = (
            0.0
            if abs(lead) < 1e-12
            else (a[r][n] - sum(a[r][c] * x[c] for c in range(r + 1, n))) / lead
        )
    return x


class Selector:
    name = "uniform"

    def __init__(
        self,
        cells,
        *,
        temperature=0.15,
        exploration=0.1,
        decay=0.97,
        prior=1.0,
        seed=0,
    ):
        if not cells:
            raise ValueError("No training cells")
        self.cells = list(cells)
        self.names = [cell_name(c) for c in self.cells]
        self.temperature, self.exploration = temperature, exploration
        self.counts = _Counts(decay, prior)  # selector's pooled evidence
        self.cell_counts = _Counts(decay, prior)  # tabular per-cell record for reporting
        self.rng = random.Random(seed)
        self.updates = 0

    # --- evidence -------------------------------------------------------------
    def keys(self, config):
        return [cell_name(config)]

    def update(self, outcomes):
        """outcomes: iterable of (config, rewards) for every prompt in the step."""
        self.counts.forget()
        self.cell_counts.forget()
        for config, rewards in outcomes:
            successes = float(sum(rewards))
            failures = float(len(rewards)) - successes
            for key in self.keys(config):
                self.counts.add(key, successes, failures)
            self.cell_counts.add(cell_name(config), successes, failures)
        self.updates += 1
        self._refit()

    def _refit(self):
        pass

    # --- policy ---------------------------------------------------------------
    def estimates(self):
        """Selector's success-probability estimate for every training cell."""
        return [self.counts.mean(name) for name in self.names]

    def probs(self):
        return [1.0 / len(self.cells)] * len(self.cells)

    def sample(self, n):
        return self.rng.choices(self.cells, weights=self.probs(), k=n)

    def snapshot(self):
        return dict(
            arm=self.name,
            probs={n: round(p, 5) for n, p in zip(self.names, self.probs(), strict=True)},
            estimates={n: round(p, 4) for n, p in zip(self.names, self.estimates(), strict=True)},
            observed={n: round(self.cell_counts.mean(n), 4) for n in self.names},
            evidence={n: round(self.cell_counts.n(n), 1) for n in self.names},
        )


class Uniform(Selector):
    name = "uniform"


class Joint(Selector):
    name = "joint"

    def probs(self):
        scores = [learnability(p) for p in self.estimates()]
        return softmax_mix(scores, self.temperature, self.exploration)


class Scalar(Selector):
    """Adaptive curriculum along one difficulty axis: bins of log2 code-space size."""

    name = "scalar"

    def __init__(self, cells, *, bins=6, **kwargs):
        super().__init__(cells, **kwargs)
        sizes = sorted({math.log2(code_space_size(c)) for c in self.cells})
        # Quantile edges over distinct sizes; overlap variants share a size, hence a bin.
        self.edges = [sizes[int(len(sizes) * i / bins)] for i in range(1, bins)]
        self.bin_of = {n: self._bin(c) for n, c in zip(self.names, self.cells, strict=True)}
        self.bins = sorted(set(self.bin_of.values()))

    def _bin(self, config):
        value = math.log2(code_space_size(config))
        return f"bin{sum(value >= e for e in self.edges)}"

    def keys(self, config):
        return [self._bin(config)]

    def estimates(self):
        return [self.counts.mean(self.bin_of[n]) for n in self.names]

    def probs(self):
        scores = [learnability(self.counts.mean(b)) for b in self.bins]
        p_bin = dict(
            zip(self.bins, softmax_mix(scores, self.temperature, self.exploration), strict=True)
        )
        sizes = {b: sum(1 for n in self.names if self.bin_of[n] == b) for b in self.bins}
        return [p_bin[self.bin_of[n]] / sizes[self.bin_of[n]] for n in self.names]


class Factorized(Selector):
    """Independent per-attribute adaptation: p(cell) proportional to a product of marginals."""

    name = "factorized"

    def keys(self, config):
        return [f"{a}={_value(config, a)}" for a in ATTRIBUTES]

    def _marginals(self):
        out = {}
        for attribute in ATTRIBUTES:
            values = sorted({_value(c, attribute) for c in self.cells})
            scores = [learnability(self.counts.mean(f"{attribute}={v}")) for v in values]
            out[attribute] = dict(
                zip(values, softmax_mix(scores, self.temperature, self.exploration), strict=True)
            )
        return out

    def estimates(self):
        # Additive-logit combination of attribute-level rates (for reporting only).
        result = []
        for config in self.cells:
            logits = [
                math.log(p / (1 - p))
                for p in (self.counts.mean(f"{a}={_value(config, a)}") for a in ATTRIBUTES)
            ]
            mean = sum(logits) / len(logits)
            result.append(1 / (1 + math.exp(-mean)))
        return result

    def probs(self):
        marginals = self._marginals()
        weights = [math.prod(marginals[a][_value(c, a)] for a in ATTRIBUTES) for c in self.cells]
        total = sum(weights)
        return [w / total for w in weights]


class JointLR(Selector):
    """Logistic success model: main effects + all pairwise attribute interactions."""

    name = "joint_lr"

    interactions = True

    def __init__(self, cells, *, l2=2.0, iterations=60, **kwargs):
        super().__init__(cells, **kwargs)
        self.l2, self.iterations = l2, iterations
        self.levels = {a: sorted({_value(c, a) for c in self.cells}) for a in ATTRIBUTES}
        self.features = [self._features(c) for c in self.cells]
        self.dim = 1 + max(max(f) for f in self.features)
        self.w = [0.0] * self.dim

    def _features(self, config):
        index, active = 1, [0]  # 0 = intercept
        onehot = {}
        for attribute in ATTRIBUTES:
            levels = self.levels[attribute]
            onehot[attribute] = index + levels.index(_value(config, attribute))
            index += len(levels)
        active.extend(onehot.values())
        if not self.interactions:
            return active
        for i, a in enumerate(ATTRIBUTES):
            for b in ATTRIBUTES[i + 1 :]:
                la, lb = self.levels[a], self.levels[b]
                active.append(
                    index + la.index(_value(config, a)) * len(lb) + lb.index(_value(config, b))
                )
                index += len(la) * len(lb)
        return active

    def _refit(self):
        """Full Newton (IRLS) on the L2-penalized binomial NLL; features are correlated."""
        data = [
            (feats, self.cell_counts.s.get(n, 0.0), self.cell_counts.n(n))
            for feats, n in zip(self.features, self.names, strict=True)
        ]
        w = list(self.w)
        for _ in range(8):
            grad = [self.l2 * x for x in w]
            hess = [[0.0] * self.dim for _ in range(self.dim)]
            for j in range(self.dim):
                hess[j][j] = self.l2
            grad[0], hess[0][0] = 0.0, 1e-4  # leave the intercept (nearly) unpenalized
            for feats, s, n in data:
                if n <= 0:
                    continue
                p = _sigmoid(sum(w[j] for j in feats))
                g, h = n * p - s, n * p * (1 - p)
                for a in feats:
                    grad[a] += g
                    row = hess[a]
                    for b in feats:
                        row[b] += h
            step = _solve(hess, grad)
            w = [wj - dj for wj, dj in zip(w, step, strict=True)]
            if max(abs(d) for d in step) < 1e-6:
                break
        self.w = w

    def estimates(self):
        return [_sigmoid(sum(self.w[j] for j in f)) for f in self.features]

    def probs(self):
        scores = [learnability(p) for p in self.estimates()]
        return softmax_mix(scores, self.temperature, self.exploration)


class AdditiveLR(JointLR):
    """Main-effects-only logistic success model (no attribute interactions)."""

    name = "additive_lr"
    interactions = False


class MixedGroupLR(JointLR):
    """Predict the frequency of mixed rollout groups directly, using one observation per puzzle."""

    name = "mixed_lr"

    def update(self, outcomes):
        observed = []
        for config, rewards in outcomes:
            if len(rewards) < 2:
                raise ValueError("Mixed-group selection requires at least two samples per puzzle")
            observed.append((config, [float(0 < sum(rewards) < len(rewards))]))
        super().update(observed)

    def probs(self):
        return softmax_mix(self.estimates(), self.temperature, self.exploration)

    def snapshot(self):
        return dict(super().snapshot(), target="mixed_group")


class SizeLR(Selector):
    """Logistic success model on [1, standardized log2 |codes|, one-hot main effects]."""

    name = "size_lr"

    def __init__(self, cells, *, l2=2.0, **kwargs):
        super().__init__(cells, **kwargs)
        self.l2 = l2
        sizes = [math.log2(code_space_size(c)) for c in self.cells]
        mean = sum(sizes) / len(sizes)
        std = (sum((x - mean) ** 2 for x in sizes) / len(sizes)) ** 0.5 or 1.0
        levels = {a: sorted({_value(c, a) for c in self.cells}) for a in ATTRIBUTES}
        self.x = []
        for config, size in zip(self.cells, sizes, strict=True):
            row = [1.0, (size - mean) / std]
            for attribute in ATTRIBUTES:
                value = _value(config, attribute)
                row += [1.0 if value == v else 0.0 for v in levels[attribute][1:]]
            self.x.append(row)
        self.dim = len(self.x[0])
        self.w = [0.0] * self.dim

    def _refit(self):
        """Newton-IRLS on the L2-penalized binomial NLL (intercept nearly unpenalized)."""
        w = list(self.w)
        for _ in range(8):
            grad = [self.l2 * v for v in w]
            hess = [[self.l2 if i == j else 0.0 for j in range(self.dim)] for i in range(self.dim)]
            grad[0], hess[0][0] = 0.0, 1e-4
            for row, name in zip(self.x, self.names, strict=True):
                n = self.cell_counts.n(name)
                if n <= 0:
                    continue
                p = _sigmoid(sum(a * b for a, b in zip(w, row, strict=True)))
                g, h = n * p - self.cell_counts.s.get(name, 0.0), n * p * (1 - p)
                for i, xi in enumerate(row):
                    if xi:
                        grad[i] += g * xi
                        for j, xj in enumerate(row):
                            if xj:
                                hess[i][j] += h * xi * xj
            step = _solve(hess, grad)
            w = [a - b for a, b in zip(w, step, strict=True)]
            if max(abs(d) for d in step) < 1e-6:
                break
        self.w = w

    def estimates(self):
        return [_sigmoid(sum(a * b for a, b in zip(self.w, row, strict=True))) for row in self.x]

    def probs(self):
        scores = [learnability(p) for p in self.estimates()]
        return softmax_mix(scores, self.temperature, self.exploration)


class Static(Selector):
    """Non-adaptive control: learnability of fixed per-cell success rates."""

    name = "static"

    def __init__(self, cells, *, fixed=None, **kwargs):
        super().__init__(cells, **kwargs)
        missing = [n for n in self.names if n not in (fixed or {})]
        if missing:
            raise ValueError(f"static selector needs fixed success rates; missing {missing}")
        self.fixed = [float(fixed[n]) for n in self.names]

    def estimates(self):
        return list(self.fixed)

    def probs(self):
        scores = [learnability(p) for p in self.fixed]
        return softmax_mix(scores, self.temperature, self.exploration)


ARMS = {
    cls.name: cls
    for cls in (
        Uniform,
        Scalar,
        Factorized,
        Joint,
        JointLR,
        MixedGroupLR,
        AdditiveLR,
        SizeLR,
        Static,
    )
}


def make_selector(arm, cells, **kwargs):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}; choose from {sorted(ARMS)}")
    return ARMS[arm](cells, **kwargs)
