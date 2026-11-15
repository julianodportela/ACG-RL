"""Difficulty landscape of a screen: do task attributes interact?

Fits nested binomial logistic models to puzzle-level success counts (k of n samples per
puzzle) with cell-level features:
  size          logit p = a + b * log2|codes|      (the scalar curriculum's difficulty axis)
  size+         size plus repeats and overlap main effects
  additive      one-hot main effects of length, symbols, repeats, overlap (factorized view)
  size+add      additive plus log2|codes|
  pairwise      additive plus all pairwise attribute interactions (joint_lr's model)
  pairwise+size pairwise plus log2|codes|
  saturated     one parameter per cell (tabular joint)
log2|codes| is itself a length x symbols interaction (L log S with repeats), so size is NOT
nested in additive; only nested pairs are F-tested, and quasi-AIC compares all models.
Samples of one puzzle are correlated and puzzles vary within a cell, so the binomial
deviance overstates evidence. The dispersion phi is estimated from the saturated model's
Pearson statistic at the puzzle level, and nested models are compared with quasi-binomial
F tests: F = (D_small - D_big) / (df_diff * phi). The script also lists cells by zone.
"""

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from acg_rl.v2.engine import read_rows
from acg_rl.v2.space import ATTRIBUTES, code_space_size, parse_cell


def fit(X, k, n, l2=1e-6, iterations=100):
    """Newton-IRLS for a binomial logistic model; returns (beta, deviance, fitted p)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = n * p * (1 - p)
        grad = X.T @ (n * p - k) + l2 * beta
        hess = (X * w[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-np.clip(X @ beta, -30, 30))), 1e-12, 1 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        term_s = np.where(k > 0, k * np.log(np.maximum(k, 1e-300) / (n * p)), 0.0)
        tail = np.maximum(n - k, 1e-300) / (n * (1 - p))
        term_f = np.where(n - k > 0, (n - k) * np.log(tail), 0.0)
    return beta, float(2 * (term_s + term_f).sum()), p


def f_sf(f, d1, d2):
    """Upper tail of the F distribution via the regularized incomplete beta (scipy-free)."""
    if f <= 0:
        return 1.0
    return _betainc(d2 / 2, d1 / 2, d2 / (d2 + d1 * f))


def _betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b) by Lentz's continued fraction."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + numerator * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + numerator / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
    return math.exp(log_front) * h / a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True, help="screen eval dir (chunks/)")
    args = p.parse_args()
    per_puzzle = defaultdict(lambda: [0, 0])
    cell_of = {}
    for row in read_rows(args.screen):
        key = row["task_id"]
        per_puzzle[key][0] += int(row["correct"])
        per_puzzle[key][1] += 1
        cell_of[key] = row["cell"]
    keys = sorted(per_puzzle)
    cells = sorted(set(cell_of.values()))
    configs = {c: parse_cell(c) for c in cells}
    k = np.array([per_puzzle[t][0] for t in keys], dtype=float)
    n = np.array([per_puzzle[t][1] for t in keys], dtype=float)
    levels = {a: sorted({getattr(cfg, a) for cfg in configs.values()}) for a in ATTRIBUTES}

    def onehot(cfg, attribute):
        return [1.0 if getattr(cfg, attribute) == v else 0.0 for v in levels[attribute][1:]]

    def features(name, kind):
        cfg = configs[name]
        size = math.log2(code_space_size(cfg))
        if kind == "size":
            return [1.0, size]
        if kind == "size+":
            return [1.0, size, float(cfg.repeats), float(cfg.overlap > 0)]
        main_effects = [1.0] + [x for a in ATTRIBUTES for x in onehot(cfg, a)]
        if kind == "additive":
            return main_effects
        if kind == "size+add":
            return main_effects + [size]
        extra = []
        for a, b in itertools.combinations(ATTRIBUTES, 2):
            extra += [x * y for x in onehot(cfg, a) for y in onehot(cfg, b)]
        if kind == "pairwise":
            return main_effects + extra
        if kind == "pairwise+size":
            return main_effects + extra + [size]
        return [1.0 if name == other else 0.0 for other in cells]  # saturated

    models = {}
    kinds = ("size", "size+", "additive", "size+add", "pairwise", "pairwise+size", "saturated")
    for kind in kinds:
        X = np.array([features(cell_of[t], kind) for t in keys])
        X = X[:, np.abs(X).sum(axis=0) > 0]  # drop all-zero columns (absent combinations)
        _, deviance, fitted = fit(X, k, n)
        models[kind] = dict(df=int(np.linalg.matrix_rank(X)), deviance=deviance, fitted=fitted)
    sat = models["saturated"]
    resid_df = len(keys) - sat["df"]
    q = sat["fitted"]
    pearson = float(((k - n * q) ** 2 / (n * q * (1 - q))).sum())
    phi = max(1.0, pearson / resid_df)

    print(f"{args.screen}: {len(cells)} cells, {len(keys)} puzzles, {int(n.sum())} samples")
    print(f"puzzle-level dispersion phi = {phi:.2f} (saturated Pearson X2 / {resid_df} df)")
    print(f"{'model':14s} {'df':>4s} {'deviance':>9s} {'QAIC':>9s}")
    for kind, m in models.items():
        qaic = m["deviance"] / phi + 2 * m["df"]
        print(f"{kind:14s} {m['df']:4d} {m['deviance']:9.1f} {qaic:9.1f}")
    for small, big in (
        ("size", "size+"),
        ("size", "size+add"),
        ("additive", "size+add"),
        ("additive", "pairwise"),
        ("size+add", "pairwise+size"),
        ("pairwise", "pairwise+size"),
        ("pairwise+size", "saturated"),
        ("pairwise", "saturated"),
    ):
        d1 = models[big]["df"] - models[small]["df"]
        gain = models[small]["deviance"] - models[big]["deviance"]
        f = gain / (d1 * phi)
        print(
            f"{small:>13s} -> {big:13s}: deviance drop {gain:7.1f} on {d1:2d} df, "
            f"F = {f:6.2f}, p = {f_sf(f, d1, resid_df):.2e}"
        )
    acc = {}
    for c in cells:
        mask = np.array([cell_of[t] == c for t in keys])
        acc[c] = k[mask].sum() / n[mask].sum()
    zones = {"trivial(>0.9)": [], "learnable(0.15-0.9)": [], "hard(<0.15)": []}
    for c in sorted(cells, key=lambda c: -acc[c]):
        if acc[c] > 0.9:
            zone = "trivial(>0.9)"
        elif acc[c] < 0.15:
            zone = "hard(<0.15)"
        else:
            zone = "learnable(0.15-0.9)"
        zones[zone].append(f"{c}:{acc[c]:.2f}")
    for zone, members in zones.items():
        print(f"{zone} [{len(members)}]: {' '.join(members)}")


if __name__ == "__main__":
    main()
