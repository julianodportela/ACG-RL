#!/usr/bin/env python
"""Compare real-data training runs: token accounting, selection quality, dev curves and final evaluations.

Differences against a reference run are reported with a paired two-level bootstrap (problems resampled with
replacement, then each problem's samples redrawn from its own outcomes). That interval covers evaluation noise only;
every run is a single training seed, so training-seed variance is not estimated here.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def read_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(path: Path) -> dict:
    run = dict(name=path.name, path=path, done=(path / "DONE").exists())
    log = path / "train_log.jsonl"
    run["log"] = read_jsonl(log) if log.exists() else []
    groups = path / "groups.jsonl"
    run["groups"] = read_jsonl(groups) if groups.exists() else []
    run["evals"] = {}
    for f in sorted((path / "eval").glob("*/*.jsonl.gz")) if (path / "eval").exists() else []:
        recs = read_jsonl(f)
        k = np.array([r["k"] for r in recs], float)
        n = np.array([r["n"] for r in recs], float)
        tok = np.array([np.mean(r["tokens"]) for r in recs], float)
        run["evals"][(f.parent.name, f.name[: -len(".jsonl.gz")])] = dict(
            ids=[r["id"] for r in recs], k=k, n=n, tokens=tok, acc=float(k.sum() / n.sum()))
    # post-hoc evaluation of the final adapter on a large held-out set: <runs>/heldout-<name>/<pool>/chunks
    held = path.parent / f"heldout-{path.name}"
    for chunks in sorted(held.glob("*/chunks")) if held.exists() else []:
        recs = [r for f in sorted(chunks.glob("*.jsonl.gz")) for r in read_jsonl(f)]
        if not recs or not (chunks.parent / "summary.json").exists():
            continue
        k = np.array([r["k"] for r in recs], float)
        n = np.array([r["n"] for r in recs], float)
        tok = np.array([np.mean(r["tokens"]) for r in recs], float)
        run["evals"][("final", "held:" + chunks.parent.name)] = dict(
            ids=[r["id"] for r in recs], k=k, n=n, tokens=tok, acc=float(k.sum() / n.sum()))
    cfg = path / "config.json"
    run["config"] = json.loads(cfg.read_text()) if cfg.exists() else {}
    return run


def training_summary(run: dict) -> dict:
    log, groups = run["log"], run["groups"]
    if not log:
        return {}
    tokens = log[-1]["tokens"]
    k = np.array([g["k"] for g in groups], float)
    n = np.array([g["n"] for g in groups], float)
    gtok = np.array([sum(g["tok"]) for g in groups], float)
    signal = k * (n - k) / n  # sum of squared centred rewards in the group
    ids = [g["i"] for g in groups]
    out = dict(
        steps=len(log), tokens=tokens, prompts_per_step=float(np.mean([r["prompts"] for r in log])),
        groups=len(groups), unique_prompts=len(set(ids)), mixed=float(np.mean((k > 0) & (k < n))),
        reward=float(k.sum() / n.sum()), tokens_per_rollout=float(gtok.sum() / n.sum()),
        signal_per_mtok=float(1e6 * signal.sum() / gtok.sum()),
        mixed_token_share=float(gtok[(k > 0) & (k < n)].sum() / gtok.sum()),
        trained_tokens=float(sum(r.get("trained_tokens", 0) for r in log)),
        grad_norm=float(np.median([r["grad_norm"] for r in log if r.get("grad_norm") is not None])),
        gen_seconds=float(sum(r["gen_seconds"] for r in log)), train_seconds=float(sum(r["train_seconds"] for r in log)),
    )
    step_of = np.array([g["step"] for g in groups])
    edges = np.quantile(step_of, [0, 0.25, 0.5, 0.75, 1.0])
    quarters = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        m = (step_of >= a) & (step_of <= b)
        quarters.append(float(1e6 * signal[m].sum() / max(1.0, gtok[m].sum())))
    out["signal_quarters"] = quarters
    return out


def paired_bootstrap(a: dict, b: dict, *, draws: int = 4000, seed: int = 0):
    """Difference a - b in mean accuracy on the shared problems, with a two-level bootstrap interval."""
    pos = {i: j for j, i in enumerate(b["ids"])}
    shared = [(j, pos[i]) for j, i in enumerate(a["ids"]) if i in pos]
    ia = np.array([s[0] for s in shared])
    ib = np.array([s[1] for s in shared])
    pa, na = a["k"][ia] / a["n"][ia], a["n"][ia].astype(int)
    pb, nb = b["k"][ib] / b["n"][ib], b["n"][ib].astype(int)
    rng = np.random.default_rng(seed)
    m = len(shared)
    diffs = np.empty(draws)
    for d in range(draws):
        pick = rng.integers(0, m, m)
        ra = rng.binomial(na[pick], pa[pick]) / na[pick]
        rb = rng.binomial(nb[pick], pb[pick]) / nb[pick]
        diffs[d] = ra.mean() - rb.mean()
    point = float(pa.mean() - pb.mean())
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return point, float(lo), float(hi), m


def label_tokens(label: str, run: dict) -> float:
    if label == "final":
        return run["log"][-1]["tokens"] / 1e6 if run["log"] else float("nan")
    return int(label.split("_")[1]) / 1e6


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--ref", type=str, default="", help="name of the reference run for paired differences")
    p.add_argument("--json", type=Path)
    args = p.parse_args()

    runs = [load_run(r) for r in args.runs if r.is_dir() and not r.name.startswith("heldout-")]
    runs = [r for r in runs if r["log"] or r["evals"]]
    width = max(len(r["name"]) for r in runs)
    print(f"{'run':{width}s} done steps  tokM  P/step uniq  mixed reward tok/roll sig/Mtok  quarters(sig/Mtok)        "
          f"trainedM  gen_s train_s")
    summaries = {}
    for r in runs:
        s = training_summary(r)
        summaries[r["name"]] = s
        if not s:
            print(f"{r['name']:{width}s} {'yes' if r['done'] else 'no':4s} (no steps yet)")
            continue
        q = " ".join(f"{x:5.1f}" for x in s["signal_quarters"])
        print(f"{r['name']:{width}s} {'yes' if r['done'] else 'no':4s} {s['steps']:5d} {s['tokens'] / 1e6:5.1f} "
              f"{s['prompts_per_step']:6.1f} {s['unique_prompts']:5d} {s['mixed']:5.3f} {s['reward']:6.3f} "
              f"{s['tokens_per_rollout']:8.0f} {s['signal_per_mtok']:8.1f}  {q}  {s['trained_tokens'] / 1e6:8.1f} "
              f"{s['gen_seconds']:6.0f} {s['train_seconds']:7.0f}")

    names = sorted({name for r in runs for (_, name) in r["evals"]})
    print("\naccuracy by training tokens (M):")
    for name in names:
        labels = sorted({lab for r in runs for (lab, nm) in r["evals"] if nm == name},
                        key=lambda lab: (lab == "final", int(lab.split("_")[1]) if lab != "final" else 0))
        print(f"  [{name}] " + " ".join(f"{lab:>12s}" for lab in labels))
        for r in runs:
            cells = []
            for lab in labels:
                e = r["evals"].get((lab, name))
                cells.append(f"{100 * e['acc']:8.2f}@{int(e['n'][0]):<3d}" if e else " " * 12)
            print(f"  {r['name']:{width}s} " + " ".join(cells))

    ref = next((r for r in runs if r["name"] == args.ref), None)
    table = {}
    if ref is not None:
        print(f"\npaired differences against {ref['name']} (percentage points; 95% interval = evaluation noise only):")
        for r in runs:
            if r is ref:
                continue
            cells = []
            for key in sorted(set(r["evals"]) & set(ref["evals"]), key=lambda kv: (kv[1], kv[0] == "final", kv[0])):
                d, lo, hi, m = paired_bootstrap(r["evals"][key], ref["evals"][key])
                table[f"{r['name']}|{key[0]}|{key[1]}"] = dict(diff=d, lo=lo, hi=hi, problems=m)
                flag = "*" if lo > 0 or hi < 0 else " "
                cells.append(f"{key[1]}/{key[0]}: {100 * d:+5.2f} [{100 * lo:+5.2f}, {100 * hi:+5.2f}]{flag}")
            print(f"  {r['name']:{width}s} " + " | ".join(cells))
    if args.json:
        args.json.write_text(json.dumps(dict(
            training=summaries, differences=table,
            evals={r["name"]: {f"{k[0]}|{k[1]}": v["acc"] for k, v in r["evals"].items()} for r in runs}), indent=1))


if __name__ == "__main__":
    main()
