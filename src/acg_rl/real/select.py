"""Prompt selectors over a finite pool.

All selectors share one interface:
    idx = selector.select(prompts=..., budget_tokens=..., group=...)
    selector.update(idx, successes, group, mean_tokens)
Selection always happens BEFORE generation and no generated rollout is ever discarded.
With budget_tokens > 0 a step is a token budget: prompts are taken in sampled order until their
predicted sampled tokens fill the step, so every arm spends the same tokens per optimizer update.

uniform   epoch-wise random permutation.
sec       tabular bandit over attribute cells (Chen et al. 2025): EMA of the expected absolute
          advantage per cell, Boltzmann sampling.
mopps     per-prompt Beta posteriors, Thompson sample on a random candidate set, keep the prompts
          closest to a 0.5 success rate (Qu et al. 2025).
tsc       Thompson-sampled curriculum over base-model solve-count bins (Koyluoglu 2026); needs the
          solve counts of a full pre-pass of the untrained model.
static    fixed weights from the pre-pass: learnability of the base model, never updated.
acg       ours. Index = expected learnability per sampled token, E[p(1-p)] / E[tokens].
          p of a prompt has a Beta posterior whose prior mean is an online logistic model over
          prompt features (attribute main effects, attribute interactions, frozen base-model
          prompt representations) shared by all prompts, and whose evidence is the prompt's own
          (decayed) rollouts; the prior strength is the beta-binomial dispersion estimated online.
          Token cost is an online log-linear model on the same features, corrected by the prompt's
          own record. Prompts are sampled in proportion to index**gamma with a uniform floor.
          Everything is fitted on the training rollouts themselves: no pre-pass, no second LLM.
"""

import math

import numpy as np


def learnability(p):
    return p * (1.0 - p)


class Selector:
    name = "base"
    STATIC = ("X", "cells", "bins", "members", "probs")

    def state_dict(self):
        return {k: v for k, v in self.__dict__.items() if k not in self.STATIC}

    def load_state_dict(self, state):
        self.__dict__.update(state)

    def __init__(self, n_pool, *, seed=0, cooldown=0, cost_init=600.0):
        self.n = n_pool
        self.cost_init = float(cost_init)
        self.rng = np.random.default_rng(seed)
        self.cooldown = cooldown
        self.last_served = np.full(n_pool, -(10**9), dtype=np.int64)
        self.serves = np.zeros(n_pool, dtype=np.int32)
        self.step = 0
        self.cost_mean = None  # EMA of tokens per rollout over served prompts
        self.diag = {}

    # -- shared helpers -------------------------------------------------------------------
    def predicted_cost(self):
        """Per-prompt expected tokens per rollout (default: one running mean for everyone)."""
        value = self.cost_mean if self.cost_mean is not None else self.cost_init
        return np.full(self.n, value)

    def _count(self, order, prompts, budget_tokens, group):
        """How many prompts of an ordered candidate list fill the step."""
        if not budget_tokens:
            return prompts
        cost = self.predicted_cost()[order] * group
        total = np.cumsum(cost)
        m = int(np.searchsorted(total, budget_tokens) + 1)
        return m

    def _draw(self, probs, prompts, budget_tokens, group, lo=4, hi=256):
        probs = np.asarray(probs, dtype=np.float64).copy()
        if self.cooldown:
            probs[self.step - self.last_served <= self.cooldown] = 0.0
        if probs.sum() <= 0:
            probs = np.ones(self.n)
        probs /= probs.sum()
        want = hi if budget_tokens else prompts
        want = min(want, int((probs > 0).sum()))
        order = self.rng.choice(self.n, size=want, replace=False, p=probs)
        m = self._count(order, prompts, budget_tokens, group)
        m = max(lo, min(m, len(order))) if budget_tokens else min(prompts, len(order))
        return order[:m]

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        raise NotImplementedError

    def update(self, idx, successes, group, mean_tokens):
        idx = np.asarray(idx)
        self.last_served[idx] = self.step
        self.serves[idx] += 1
        batch_cost = float(np.mean(mean_tokens))
        self.cost_mean = batch_cost if self.cost_mean is None else 0.9 * self.cost_mean + 0.1 * batch_cost
        self._update(idx, np.asarray(successes, dtype=np.float64), group, np.asarray(mean_tokens, dtype=np.float64))
        self.step += 1

    def _update(self, idx, k, group, tokens):
        pass

    def snapshot(self):
        return dict(self.diag)


class Uniform(Selector):
    name = "uniform"

    def __init__(self, n_pool, **kw):
        super().__init__(n_pool, **kw)
        self.queue = np.empty(0, dtype=np.int64)

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        want = 256 if budget_tokens else prompts
        while len(self.queue) < want:
            self.queue = np.concatenate([self.queue, self.rng.permutation(self.n)])
        m = self._count(self.queue[:want], prompts, budget_tokens, group)
        m = max(4, min(m, want)) if budget_tokens else prompts
        out, self.queue = self.queue[:m], self.queue[m:]
        return out


class Blocked(Selector):
    """Uniform over the pool in the long run, but every step takes all its prompts from one cell.

    A cell is chosen with probability proportional to (members x running token cost of the cell), and the step is
    filled to the token budget with that cell's prompts (a permutation queue per cell), so steps have about equal
    tokens and every prompt is served about equally often. No outcome is used for selection: this isolates the
    effect of batch composition from the effect of choosing which prompts to train on.
    """

    name = "blocked"

    def __init__(self, n_pool, cells, **kw):
        super().__init__(n_pool, **kw)
        self.cells = np.asarray(cells)
        self.n_cells = int(self.cells.max()) + 1
        self.members = [np.flatnonzero(self.cells == c) for c in range(self.n_cells)]
        self.queues = [np.empty(0, dtype=np.int64) for _ in range(self.n_cells)]
        self.cell_cost = np.full(self.n_cells, np.nan)

    def predicted_cost(self):
        base = self.cost_mean if self.cost_mean is not None else self.cost_init
        per_cell = np.where(np.isnan(self.cell_cost), base, self.cell_cost)
        return per_cell[self.cells]

    def _pull(self, c, k):
        """Up to k distinct prompts from the front of cell c's queue (refilled with fresh permutations)."""
        k = min(k, len(self.members[c]))
        got, seen = [], set()
        while len(got) < k:
            if len(self.queues[c]) == 0:
                self.queues[c] = self.rng.permutation(self.members[c])
            x = int(self.queues[c][0])
            self.queues[c] = self.queues[c][1:]
            if x not in seen:
                seen.add(x)
                got.append(x)
        return got

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        base = self.cost_mean if self.cost_mean is not None else self.cost_init
        per_cell = np.where(np.isnan(self.cell_cost), base, self.cell_cost)
        sizes = np.array([len(m) for m in self.members], dtype=np.float64)
        w = sizes * (per_cell if budget_tokens else 1.0)
        want = 256 if budget_tokens else prompts
        order, taken = [], []
        while len(order) < want and len(taken) < self.n_cells:
            ww = w.copy()
            ww[taken] = 0.0
            if ww.sum() <= 0:
                break
            c = int(self.rng.choice(self.n_cells, p=ww / ww.sum()))
            taken.append(c)
            order.extend(self._pull(c, want - len(order)))
            if not budget_tokens or self._count(np.array(order), prompts, budget_tokens, group) <= len(order):
                break
        arr = np.array(order, dtype=np.int64)
        m = self._count(arr, prompts, budget_tokens, group) if budget_tokens else prompts
        m = max(min(4, len(arr)), min(m, len(arr)))
        out, rest = arr[:m], arr[m:]
        for c in taken:  # unserved prompts go back to the front of their queues, in order
            back = rest[self.cells[rest] == c]
            if len(back):
                self.queues[c] = np.concatenate([back, self.queues[c]])
        self.diag = dict(cell=int(taken[0]), cells_used=int(len(np.unique(self.cells[out]))))
        return out

    def _update(self, idx, k, group, tokens):
        for c in np.unique(self.cells[idx]):
            v = float(tokens[self.cells[idx] == c].mean())
            self.cell_cost[c] = v if np.isnan(self.cell_cost[c]) else 0.7 * self.cell_cost[c] + 0.3 * v


class Static(Selector):
    """Fixed sampling weights (e.g. base-model learnability from a pre-pass)."""

    name = "static"

    def __init__(self, n_pool, weights, *, floor=0.0, **kw):
        super().__init__(n_pool, **kw)
        w = np.asarray(weights, dtype=np.float64)
        self.probs = (1 - floor) * w / w.sum() + floor / n_pool

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        return self._draw(self.probs, prompts, budget_tokens, group)


class SEC(Selector):
    """Self-Evolving Curriculum: Q(c) <- a r(c) + (1-a) Q(c), r = mean expected |advantage|."""

    name = "sec"

    def __init__(self, n_pool, cells, *, alpha=0.5, temperature=0.4, **kw):
        super().__init__(n_pool, **kw)
        self.cells = np.asarray(cells)
        self.n_cells = int(self.cells.max()) + 1
        self.members = [np.flatnonzero(self.cells == c) for c in range(self.n_cells)]
        self.q = np.zeros(self.n_cells)
        self.alpha, self.temperature = alpha, temperature

    def cell_probs(self):
        z = self.q / self.temperature
        z -= z.max()
        e = np.exp(z)
        e[[len(m) == 0 for m in self.members]] = 0.0
        return e / e.sum()

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        pc = self.cell_probs()
        sizes = np.array([max(1, len(m)) for m in self.members])
        probs = (pc / sizes)[self.cells]  # category by softmax, problem uniform within category
        self.diag = dict(cell_probs=[round(float(x), 4) for x in pc])
        return self._draw(probs, prompts, budget_tokens, group)

    def _update(self, idx, k, group, tokens):
        p = k / group
        reward = 2.0 * np.sqrt(p * (1 - p))  # E|A| under std-normalised group advantages
        for c in np.unique(self.cells[idx]):
            r = float(reward[self.cells[idx] == c].mean())
            self.q[c] = self.alpha * r + (1 - self.alpha) * self.q[c]


class TSC(Selector):
    """Thompson-sampled curriculum over bins (Kalman belief on the reward spread per bin)."""

    name = "tsc"

    def __init__(self, n_pool, bins, *, m0=0.3, v0=0.01, noise=0.0356, growth=1e-5, **kw):
        super().__init__(n_pool, **kw)
        self.bins = np.asarray(bins)
        self.n_bins = int(self.bins.max()) + 1
        self.members = [np.flatnonzero(self.bins == b) for b in range(self.n_bins)]
        self.m = np.full(self.n_bins, m0)
        self.v = np.full(self.n_bins, v0)
        self.v0, self.noise, self.growth = v0, noise, growth

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        want = 256 if budget_tokens else prompts
        chosen, used = [], set()
        nonempty = np.array([len(m) > 0 for m in self.members])
        counts = np.zeros(self.n_bins, dtype=int)
        for _ in range(want):
            draw = self.rng.normal(self.m, np.sqrt(self.v))
            draw[~nonempty] = -np.inf
            b = int(np.argmax(draw))
            for _ in range(20):
                i = int(self.rng.choice(self.members[b]))
                if i not in used and self.step - self.last_served[i] > self.cooldown:
                    break
            used.add(i)
            chosen.append(i)
            counts[b] += 1
        order = np.array(chosen)
        m = self._count(order, prompts, budget_tokens, group)
        m = max(4, min(m, len(order))) if budget_tokens else prompts
        self.diag = dict(bin_mean=[round(float(x), 3) for x in self.m])
        return order[:m]

    def _update(self, idx, k, group, tokens):
        spread = np.sqrt(k * (group - k)) / group
        served = set()
        for i, z in zip(idx, spread, strict=True):
            b = int(self.bins[i])
            pred = self.v[b] + self.growth
            gain = pred / (pred + self.noise)
            self.m[b] += gain * (z - self.m[b])
            self.v[b] = (1 - gain) * pred
            served.add(b)
        for b in range(self.n_bins):
            if b not in served:
                self.v[b] = min(self.v[b] + self.growth, self.v0)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


_lgamma = np.vectorize(math.lgamma, otypes=[float])


def _betaln(a, b):
    return _lgamma(a) + _lgamma(b) - _lgamma(a + b)


class MoPPS(Selector):
    """Model Predictive Prompt Selection: tabular Beta posteriors + Thompson sampling."""

    name = "mopps"

    def __init__(self, n_pool, *, target=0.5, decay=1.0, candidates=16, **kw):
        super().__init__(n_pool, **kw)
        self.a = np.ones(n_pool)
        self.b = np.ones(n_pool)
        self.target, self.decay, self.candidates = target, decay, candidates

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        pool = np.flatnonzero(self.step - self.last_served > self.cooldown)
        size = min(len(pool), self.candidates * prompts)
        cand = self.rng.choice(pool, size=size, replace=False)
        draw = self.rng.beta(self.a[cand], self.b[cand])
        order = cand[np.argsort(np.abs(draw - self.target), kind="stable")]
        m = self._count(order, prompts, budget_tokens, group)
        m = max(4, min(m, len(order))) if budget_tokens else min(prompts, len(order))
        chosen = order[:m]
        self.diag = dict(p_sel=round(float((self.a[chosen] / (self.a[chosen] + self.b[chosen])).mean()), 4),
                         seen=round(float((self.serves[chosen] > 0).mean()), 3))
        return chosen

    def _update(self, idx, k, group, tokens):
        self.a[idx] = self.decay * self.a[idx] + (1 - self.decay) + k
        self.b[idx] = self.decay * self.b[idx] + (1 - self.decay) + (group - k)


class ACG(Selector):
    """Expected learnability per token from a shared feature model plus per-prompt evidence.

    X: [N, d] feature matrix (first column is the intercept).
    """

    name = "acg"
    GRID = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, 64.0])

    def __init__(self, n_pool, X, *, gamma=2.0, kappa=1.0, alpha=1.0, floor=0.1, decay=0.995, own_decay=0.99,
                 ridge=1.0, ridge_scale=None, strength=0.0, thompson=1.0, memory=True,
                 max_visits=0, cost_features=True, top_frac=0.0, warmup=0, headroom=0.0, **kw):
        super().__init__(n_pool, **kw)
        # top_frac > 0: sample only among the best top_frac of the pool by index (gamma then acts inside that set);
        # warmup: number of observed groups before the index is trusted (uniform until then);
        # headroom: exponent on (1 - p) in the index (0 = none).
        self.top_frac, self.warmup, self.headroom = float(top_frac), int(warmup), float(headroom)
        self.X = np.asarray(X, dtype=np.float64)
        self.d = self.X.shape[1]
        self.gamma, self.kappa, self.floor = gamma, kappa, floor
        self.alpha = float(alpha)  # exponent on the expected learnability (1 = signal, 2 = self-improvement)
        self.decay, self.own_decay, self.thompson = decay, own_decay, thompson
        self.memory, self.max_visits = bool(memory), int(max_visits)
        pen = np.full(self.d, ridge) if ridge_scale is None else ridge * np.asarray(ridge_scale, dtype=np.float64)
        pen[0] = 1e-2  # the intercept is (almost) free
        self.penalty = pen
        self.w = np.zeros(self.d)
        self.cov = np.diag(1.0 / pen)
        self.wc = np.zeros(self.d)  # cost model on log tokens
        self.cost_features = cost_features
        self.log_cost0 = math.log(self.cost_init)
        self.cost_cal = 1.0  # realised / predicted tokens (corrects the log-scale and selection bias)
        self.cal_rate = 0.3  # multiplicative step of that correction per training step
        self.fixed_strength = float(strength)  # 0 = estimate the beta-binomial dispersion online
        self.strength = self.fixed_strength if self.fixed_strength > 0 else 2.0
        self.grid_ll = np.zeros(len(self.GRID))
        self.grid_n = 0
        # history of served groups
        self.h_idx, self.h_k, self.h_n, self.h_step, self.h_logc = [], [], [], [], []
        # per-prompt evidence (decayed when read)
        self.own_k = np.zeros(n_pool)
        self.own_n = np.zeros(n_pool)
        self.own_cost = np.zeros(n_pool)
        self.own_step = np.zeros(n_pool, dtype=np.int64)
        self._last = None

    # -- shared model -----------------------------------------------------------------------
    def _fit(self):
        if not self.h_idx:
            return
        idx = np.asarray(self.h_idx)
        k = np.asarray(self.h_k)
        n = np.asarray(self.h_n)
        age = self.step - np.asarray(self.h_step)
        wt = self.decay ** age
        keep = wt > 1e-3
        idx, k, n, wt = idx[keep], k[keep], n[keep], wt[keep]
        # rollouts of one prompt are positively correlated (beta-binomial): quasi-likelihood weight
        quasi = wt * (self.strength + 1.0) / (self.strength + n)
        A = self.X[idx]

        def objective(v):
            z = np.clip(A @ v, -30, 30)
            # k log p + (n - k) log(1 - p), written stably
            return float(np.sum(quasi * (k * z - n * np.logaddexp(0.0, z))) - 0.5 * np.sum(self.penalty * v * v))

        w = self.w.copy()
        f = objective(w)
        for _ in range(8):  # damped Newton: the objective is concave, backtracking guarantees ascent
            p = _sigmoid(A @ w)
            grad = A.T @ (quasi * (k - n * p)) - self.penalty * w
            H = (A * (quasi * n * p * (1 - p))[:, None]).T @ A + np.diag(self.penalty)
            try:
                delta = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            t = 1.0
            while t > 1e-4:
                cand = w + t * delta
                f_new = objective(cand)
                if f_new >= f:
                    break
                t *= 0.5
            if t <= 1e-4:
                break
            w, gain, f = cand, f_new - f, f_new
            if gain < 1e-6:
                break
        self.w = w
        p = _sigmoid(A @ w)
        H = (A * (quasi * n * p * (1 - p))[:, None]).T @ A + np.diag(self.penalty)
        try:
            self.cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            pass
        y = np.asarray(self.h_logc)[keep]
        self.log_cost0 = float(np.average(y, weights=wt))
        if self.cost_features:
            Hc = (A * wt[:, None]).T @ A + np.diag(self.penalty * 4.0 + 1e-6)
            self.wc = np.linalg.solve(Hc, A.T @ (wt * (y - self.log_cost0)))

    def model_p(self, w=None):
        return _sigmoid(self.X @ (self.w if w is None else w))

    def model_cost(self):
        return self.cost_cal * np.exp(self.log_cost0 + (self.X @ self.wc if self.cost_features else 0.0))

    # -- per-prompt posterior ---------------------------------------------------------------
    def _evidence(self):
        if not self.memory:
            return np.zeros(self.n), np.zeros(self.n)
        fade = self.own_decay ** (self.step - self.own_step)
        return self.own_k * fade, self.own_n * fade

    def posterior(self, w=None):
        """Beta posterior of each prompt's success probability: (mean, expected p(1-p))."""
        p0 = np.clip(self.model_p(w), 1e-4, 1 - 1e-4)
        k, n = self._evidence()
        a = self.strength * p0 + k
        b = self.strength * (1 - p0) + (n - k)
        return a / (a + b), a * b / ((a + b) * (a + b + 1.0))

    def predicted_cost(self):
        cost = self.model_cost()
        if self.memory:
            _, n = self._evidence()
            seen = self.own_n > 0
            cost = np.where(seen, (4.0 * cost + n * self.own_cost) / (4.0 + n), cost)
        return cost

    # -- selection ---------------------------------------------------------------------------
    def select(self, *, prompts=16, budget_tokens=0, group=8):
        w = None
        if self.thompson > 0:
            try:
                L = np.linalg.cholesky(self.cov + 1e-9 * np.eye(self.d))
                w = self.w + self.thompson * (L @ self.rng.standard_normal(self.d))
            except np.linalg.LinAlgError:
                w = None
        p_draw, learn = self.posterior(w)
        cost = self.predicted_cost()
        index = np.maximum(learn, 1e-12) ** self.alpha / np.maximum(cost, 1.0) ** self.kappa
        if self.headroom:
            index = index * np.maximum(1.0 - p_draw, 1e-6) ** self.headroom
        if len(self.h_idx) < self.warmup:
            index = np.ones(self.n)
        elif self.top_frac > 0:
            ranked = index.copy()
            if self.cooldown:  # the top set is formed among prompts that may be served now
                ranked[self.step - self.last_served <= self.cooldown] = -np.inf
            if self.max_visits:
                ranked[self.serves >= self.max_visits] = -np.inf
            m = max(4 * 64, int(math.ceil(self.top_frac * self.n)))
            cut = np.partition(ranked, -min(m, self.n))[-min(m, self.n)]
            index = np.where(ranked >= cut, index, 0.0)
        s = (index / index.max()) ** self.gamma
        if self.max_visits:
            s[self.serves >= self.max_visits] = 0.0
        probs = (1 - self.floor) * s / s.sum() + self.floor / self.n
        idx = self._draw(probs, prompts, budget_tokens, group)
        p_mean, _ = self.posterior()
        p_prior = self.model_p()
        self._last = dict(idx=idx, p=p_mean[idx], prior=p_prior[idx], cost=cost[idx],
                          first=self.own_n[idx] == 0)
        _, learn_mean = self.posterior()
        self.diag = dict(ess=round(1.0 / float((probs**2).sum()), 1), p_sel=round(float(p_mean[idx].mean()), 4),
                         l_sel=round(float(learn_mean[idx].mean()), 4),
                         cost_sel=round(float(cost[idx].mean()), 1),
                         seen=round(float((self.serves[idx] > 0).mean()), 3), strength=self.strength)
        return idx

    def _update(self, idx, k, group, tokens):
        last = self._last
        if last is not None and len(last["idx"]) == len(idx):
            obs = k / group
            ratio = float(np.mean(tokens) / max(1.0, np.mean(last["cost"])))
            self.diag.update(
                brier=round(float(np.mean((last["p"] - obs) ** 2)), 4),
                corr=round(float(np.corrcoef(last["p"], obs)[0, 1]), 3)
                if np.std(last["p"]) > 0 and np.std(obs) > 0 else None,
                cost_ratio=round(ratio, 3),
            )
            self.cost_cal = float(np.clip(self.cost_cal * ratio**self.cal_rate, 0.5, 3.0))
            first = last["first"]
            if self.fixed_strength <= 0 and first.any() and self.step >= 10:
                p0 = np.clip(last["prior"][first], 1e-3, 1 - 1e-3)
                kk = k[first]
                for j, sj in enumerate(self.GRID):
                    self.grid_ll[j] = 0.999 * self.grid_ll[j] + float(np.sum(
                        _betaln(kk + sj * p0, group - kk + sj * (1 - p0)) - _betaln(sj * p0, sj * (1 - p0))))
                self.grid_n += int(first.sum())
                if self.grid_n >= 64:
                    self.strength = float(self.GRID[int(np.argmax(self.grid_ll))])
        fade = self.own_decay ** (self.step - self.own_step[idx])
        seen = self.own_n[idx] > 0
        self.own_cost[idx] = np.where(seen, 0.5 * self.own_cost[idx] + 0.5 * tokens, tokens)
        self.own_k[idx] = self.own_k[idx] * fade + k
        self.own_n[idx] = self.own_n[idx] * fade + group
        self.own_step[idx] = self.step
        self.h_idx += [int(i) for i in idx]
        self.h_k += [float(x) for x in k]
        self.h_n += [float(group)] * len(idx)
        self.h_step += [self.step] * len(idx)
        self.h_logc += [math.log(max(1.0, float(t))) for t in tokens]
        self.step += 1  # fit as of the next step, then restore (the base class increments once)
        self._fit()
        self.step -= 1


class GPSAcq(ACG):
    """Acquisition rule of GPS (Qu et al., 2026b; released code) on top of the shared online predictor.

    Score of a prompt = -(p_hat - target)^2 / 2 + diversity * min-distance to the prompts already chosen for this
    step and to the previous step's batch, picked greedily; distance = sqrt(||x - x'||_2 / dim) on standardised
    embeddings Z. Cost-blind and without per-prompt memory, as in the original. The cost model is still fitted,
    but only to size token-normalised steps.
    """

    name = "gpsacq"
    STATIC = Selector.STATIC + ("Z",)

    def __init__(self, n_pool, X, Z, *, diversity=0.5, target=0.5, **kw):
        kw.setdefault("memory", False)
        kw.setdefault("thompson", 0.0)
        super().__init__(n_pool, X, **kw)
        self.Z = np.asarray(Z, dtype=np.float64)
        self.diversity, self.target = float(diversity), float(target)
        self.prev = np.empty(0, dtype=np.int64)

    def _distance(self, anchors):
        """Min over anchors of sqrt(euclidean / dim), for every prompt."""
        if len(anchors) == 0:
            return np.zeros(self.n)
        A = self.Z[anchors]
        sq = (self.Z**2).sum(1)[:, None] - 2.0 * self.Z @ A.T + (A**2).sum(1)[None, :]
        return np.sqrt(np.sqrt(np.maximum(sq, 0.0)) / self.Z.shape[1]).min(1)

    def select(self, *, prompts=16, budget_tokens=0, group=8):
        p_mean, _ = self.posterior()
        cost = self.predicted_cost()
        base = -((p_mean - self.target) ** 2) / 2.0
        blocked = self.step - self.last_served <= self.cooldown if self.cooldown else np.zeros(self.n, dtype=bool)
        mind = self._distance(self.prev) if len(self.prev) else None
        chosen, spent = [], 0.0
        limit = 256 if budget_tokens else prompts
        while len(chosen) < limit:
            score = base.copy()
            if chosen or mind is not None:
                score = score + self.diversity * (mind if mind is not None else 0.0)
            score[blocked] = -np.inf
            if chosen:
                score[chosen] = -np.inf
            i = int(np.argmax(score))
            if not np.isfinite(score[i]):
                break
            chosen.append(i)
            d = self._distance(np.array([i]))
            mind = d if mind is None else np.minimum(mind, d)
            spent += float(cost[i]) * group
            if budget_tokens and spent >= budget_tokens and len(chosen) >= 4:
                break
        idx = np.array(chosen, dtype=np.int64)
        self.prev = idx.copy()
        self._last = dict(idx=idx, p=p_mean[idx], prior=self.model_p()[idx], cost=cost[idx], first=self.own_n[idx] == 0)
        self.diag = dict(p_sel=round(float(p_mean[idx].mean()), 4), cost_sel=round(float(cost[idx].mean()), 1),
                         seen=round(float((self.serves[idx] > 0).mean()), 3), strength=self.strength)
        return idx


# -- feature construction ------------------------------------------------------------------
def attribute_features(rows, names, *, interactions=True, min_count=20):
    """One-hot main effects (+ pairwise interaction indicators) for the listed attributes.

    Returns (X [N, d] with intercept first, column labels, ridge scale per column).
    Interaction columns for combinations with fewer than min_count prompts are dropped.
    """
    n = len(rows)
    cols, labels, scale = [np.ones(n)], ["1"], [0.0]
    values = {a: sorted({r["attrs"][a] for r in rows}) for a in names}
    onehots = {}
    for a in names:
        for v in values[a]:
            col = np.array([1.0 if r["attrs"][a] == v else 0.0 for r in rows])
            onehots[(a, v)] = col
            if len(values[a]) > 1:
                cols.append(col)
                labels.append(f"{a}={v}")
                scale.append(1.0)
    if interactions:
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                for va in values[a]:
                    for vb in values[b]:
                        col = onehots[(a, va)] * onehots[(b, vb)]
                        if col.sum() >= min_count:
                            cols.append(col)
                            labels.append(f"{a}={va}&{b}={vb}")
                            scale.append(2.0)
    return np.stack(cols, axis=1), labels, np.array(scale)


def hidden_features(feats, k=32):
    """PCA of frozen prompt representations: [N, L, H] -> standardised [N, L*k]."""
    out = []
    for layer in range(feats.shape[1]):
        A = feats[:, layer].astype(np.float32)
        A = A - A.mean(axis=0, keepdims=True)
        A /= A.std() + 1e-6
        # randomized range finder is enough here; exact SVD of the covariance is cheap for H <= 4096
        cov = (A.T @ A) / len(A)
        vals, vecs = np.linalg.eigh(cov.astype(np.float64))
        top = vecs[:, np.argsort(vals)[::-1][:k]]
        Z = A.astype(np.float64) @ top
        Z /= Z.std(axis=0, keepdims=True) + 1e-9
        out.append(Z)
    return np.concatenate(out, axis=1)


def cells_from_attributes(rows, names):
    keys = [tuple(r["attrs"][a] for a in names) for r in rows]
    index = {key: i for i, key in enumerate(sorted(set(keys)))}
    return np.array([index[key] for key in keys]), ["|".join(key) for key in sorted(index)]
