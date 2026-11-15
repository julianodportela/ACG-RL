"""Offline analysis of the curriculum selectors (CPU only, no model calls).

1. simulate: run every selector against a fixed landscape of true per-cell success rates
   (a base model's screen) with Bernoulli rewards, as in training (prompts per step x group).
   Reports the expected informative-group rate per step, i.e. how fast and how well each
   difficulty model finds the frontier when the frontier does not move. Two references:
   uniform (no model) and the oracle (static selector given the true rates).
2. prequential: replay a run's logged rollouts in order; before each step, every selector's
   difficulty model (fitted on the earlier steps only, with its forgetting) predicts the
   success rate of each sampled prompt's cell. Reports the mean log-loss and Brier score of
   those predictions: a direct measure of how well each pooling structure estimates a moving
   landscape from the evidence a curriculum actually gets.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from acg_rl.v2.curricula import ARMS, make_selector
from acg_rl.v2.space import cell_name, parse_cell

SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-v2")
OOD = ["L2S5NO8", "L2S6RO0", "L3S4NO8", "L3S5RO0", "L4S4RO8", "L4S5NO0"]


def p_mixed(p, group):
    return 1 - p**group - (1 - p) ** group


def landscape(screen: Path, cap: str):
    cells = json.loads((screen / "summary.json").read_text())["cells"]
    return {n: c.get("acc_at_cap", {}).get(cap, c["acc"]) for n, c in cells.items()}


def simulate(truth, arms, steps, prompts, group, reps, seed):
    names = sorted(n for n in truth if n not in OOD)
    cells = [parse_cell(n) for n in names]
    results = {}
    for arm in arms:
        curves = np.zeros((reps, steps))
        for rep in range(reps):
            rng = random.Random(seed * 1000 + rep)
            extra = {"fixed": truth} if arm == "static" else {}
            selector = make_selector(arm, cells, seed=seed * 1000 + rep, **extra)
            for t in range(steps):
                probs = selector.probs()
                # Expected informative rate of this step's sampling distribution.
                curves[rep, t] = sum(
                    w * p_mixed(truth[n], group) for w, n in zip(probs, names, strict=True)
                )
                chosen = selector.sample(prompts)
                outcomes = []
                for c in chosen:
                    p = truth[cell_name(c)]
                    outcomes.append((c, [float(rng.random() < p) for _ in range(group)]))
                selector.update(outcomes)
        results[arm] = curves.mean(axis=0)
    best = max(p_mixed(truth[n], group) for n in names)
    return results, best


def prequential(run: Path, arms):
    rows = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()]
    rows = list({r["step"]: r for r in rows}.values())
    config = json.loads((run / "config.json").read_text())
    group = config.get("group", 8)
    cells = [parse_cell(n) for n in config["train_cells"]]
    # Rebuild per-prompt outcomes from the rollout log (exact per-prompt reward vectors).
    import gzip

    per_step = {}
    with gzip.open(run / "rollouts.jsonl.gz", "rt") as stream:
        try:
            for line in stream:
                r = json.loads(line)
                per_step.setdefault(r["step"], {}).setdefault(r["task_id"], [r["cell"], []])
                per_step[r["step"]][r["task_id"]][1].append(r["reward"])
        except (EOFError, json.JSONDecodeError):  # the run is still appending
            pass
    # A resumed run re-logs the steps after its checkpoint; keep complete groups only.
    per_step = {
        s: {t: v for t, v in tasks.items() if len(v[1]) % group == 0}
        for s, tasks in per_step.items()
    }
    steps = sorted(s for s in per_step if s <= rows[-1]["step"])
    scores = {}
    for arm in arms:
        selector = make_selector(arm, cells, seed=0)
        loss, brier, n = 0.0, 0.0, 0
        for s in steps:
            estimate = dict(zip(selector.names, selector.estimates(), strict=True))
            outcomes = []
            for cell, rewards in per_step[s].values():
                p = min(max(estimate[cell], 1e-4), 1 - 1e-4)
                for r in rewards:
                    loss -= math.log(p if r else 1 - p)
                    brier += (p - r) ** 2
                    n += 1
                outcomes.append((parse_cell(cell), rewards))
            selector.update(outcomes)
        scores[arm] = dict(log_loss=loss / n, brier=brier / n, samples=n, steps=len(steps))
    return scores, group


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, help="screen eval dir (simulate)")
    p.add_argument("--cap", default="12288", help="success rate within this many tokens")
    p.add_argument("--steps", type=int, default=90)
    p.add_argument("--prompts", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--reps", type=int, default=40)
    p.add_argument("--runs", nargs="*", default=[], help="run dirs to replay (prequential)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = {}
    if args.screen:
        truth = landscape(args.screen, args.cap)
        arms = [a for a in ARMS]
        curves, best = simulate(
            truth, arms, args.steps, args.prompts, args.group, args.reps, seed=1
        )
        print(f"simulate on {args.screen} (rates within {args.cap} tokens); best cell {best:.3f}")
        marks = [0, 4, 9, 19, 39, args.steps - 1]
        print(f"{'arm':12s} " + " ".join(f"step{m + 1:>4d}" for m in marks) + "   mean")
        for arm, curve in curves.items():
            values = " ".join(f"{curve[m]:8.3f}" for m in marks if m < len(curve))
            print(f"{arm:12s} {values}  {curve.mean():.3f}")
        report["simulate"] = {a: c.tolist() for a, c in curves.items()}
    for run in args.runs:
        run = Path(run)
        # uniform keeps the same tabular estimates as joint, so it is not listed separately.
        scores, _ = prequential(run, [a for a in ARMS if a not in ("static", "uniform")])
        print(f"prequential replay of {run.name} ({scores['joint']['steps']} steps):")
        for arm, s in sorted(scores.items(), key=lambda kv: kv[1]["log_loss"]):
            print(f"  {arm:12s} log-loss {s['log_loss']:.4f}  brier {s['brier']:.4f}")
        report.setdefault("prequential", {})[run.name] = scores
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
