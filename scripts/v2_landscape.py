"""Difficulty landscape of a screen: do task attributes interact? Which cells are learnable?

Fits nested binomial logistic models to per-cell solve rates:
  scalar        logit p = a + b * log2|codes|
  scalar+       scalar plus repeats and overlap main effects
  additive      main effects of length, symbols, repeats, overlap
  pairwise      additive plus all pairwise attribute interactions (ridge 1e-3)
Deviance differences quantify how much difficulty depends on combinations beyond what the
attributes (or the search-space size) explain separately. Responses within a puzzle are
correlated, so deviances are reported with a puzzle-level dispersion estimate.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

from acg_rl.v2.curricula import _solve
from acg_rl.v2.space import ATTRIBUTES, code_space_size, parse_cell


def fit(rows, features, l2=1e-3, iterations=50):
    dim = len(features(rows[0][0]))
    w = [0.0] * dim
    for _ in range(iterations):
        grad = [l2 * x for x in w]
        hess = [[(l2 if i == j else 0.0) for j in range(dim)] for i in range(dim)]
        for cell, s, n in rows:
            x = features(cell)
            z = max(-30.0, min(30.0, sum(a * b for a, b in zip(w, x, strict=True))))
            p = 1 / (1 + math.exp(-z))
            for i, xi in enumerate(x):
                if xi:
                    grad[i] += (n * p - s) * xi
                    for j, xj in enumerate(x):
                        if xj:
                            hess[i][j] += n * p * (1 - p) * xi * xj
        step = _solve(hess, grad)
        w = [a - b for a, b in zip(w, step, strict=True)]
        if max(abs(v) for v in step) < 1e-8:
            break
    deviance = 0.0
    for cell, s, n in rows:
        x = features(cell)
        p = 1 / (
            1 + math.exp(-max(-30.0, min(30.0, sum(a * b for a, b in zip(w, x, strict=True)))))
        )
        p = min(max(p, 1e-9), 1 - 1e-9)
        for k, q in ((s, p), (n - s, 1 - p)):
            if k:
                deviance += 2 * k * math.log(k / (n * q))
    return dict(params=dim, deviance=deviance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True, help="eval dir with summary.json")
    args = p.parse_args()
    summary = json.loads((args.screen / "summary.json").read_text())
    rows = []
    for name, c in summary["cells"].items():
        cell = parse_cell(name)
        rows.append((cell, round(c["acc"] * c["n"]), c["n"]))
    levels = {a: sorted({getattr(r[0], a) for r in rows}) for a in ATTRIBUTES}

    def onehot(cell, attribute):
        values = levels[attribute][1:]  # first level is the baseline
        return [1.0 if getattr(cell, attribute) == v else 0.0 for v in values]

    def additive(cell):
        return [1.0] + [x for a in ATTRIBUTES for x in onehot(cell, a)]

    def pairwise(cell):
        base = additive(cell)
        extra = []
        for a, b in itertools.combinations(ATTRIBUTES, 2):
            extra += [x * y for x in onehot(cell, a) for y in onehot(cell, b)]
        return base + extra

    def scalar(cell):
        return [1.0, math.log2(code_space_size(cell))]

    def scalar_plus(cell):
        return scalar(cell) + [1.0 if cell.repeats else 0.0, 1.0 if cell.overlap > 0 else 0.0]

    models = {
        "scalar": fit(rows, scalar),
        "scalar+": fit(rows, scalar_plus),
        "additive": fit(rows, additive),
        "pairwise": fit(rows, pairwise),
    }
    # Puzzle-level dispersion: samples per puzzle are correlated (4 per puzzle).
    per_puzzle = summary["rows"] / sum(c["puzzles"] for c in summary["cells"].values())
    print(f"cells={len(rows)} responses/cell~{rows[0][2]} samples/puzzle~{per_puzzle:.1f}")
    print(f"{'model':9s} {'params':>6s} {'deviance':>9s} {'dev/cell':>8s}")
    for name, m in models.items():
        print(f"{name:9s} {m['params']:6d} {m['deviance']:9.1f} {m['deviance'] / len(rows):8.2f}")
    gap = models["additive"]["deviance"] - models["pairwise"]["deviance"]
    df = models["pairwise"]["params"] - models["additive"]["params"]
    print(f"interaction deviance reduction: {gap:.1f} on {df} df (divide by ~{per_puzzle:.0f} for")
    print("  a conservative puzzle-level comparison against chi-square with that df)")
    zones = {"trivial(>0.9)": [], "learnable(0.15-0.9)": [], "hard(<0.15)": []}
    for name, c in sorted(summary["cells"].items(), key=lambda kv: -kv[1]["acc"]):
        zone = (
            "trivial(>0.9)"
            if c["acc"] > 0.9
            else "hard(<0.15)"
            if c["acc"] < 0.15
            else "learnable(0.15-0.9)"
        )
        zones[zone].append(f"{name}:{c['acc']:.2f}")
    for zone, cells in zones.items():
        print(f"{zone} [{len(cells)}]: {' '.join(cells)}")


if __name__ == "__main__":
    main()
