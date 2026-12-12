"""Aggregate v2 runs: equal-budget comparison, training dynamics, and paired uncertainty.

For every run directory with a train_log.jsonl:
  * training dynamics: informative-group rate (groups with mixed rewards, the only ones that
    carry a GRPO gradient), gradient-token fraction, how much of the sampling went to cells
    that were learnable for the base model, effective number of cells sampled;
  * held-out evaluation: macro accuracy on training cells and held-out (OOD) cells, per
    difficulty zone of the base model, gains over the base model's screen;
  * paired bootstrap over eval puzzles (same puzzles and sampling seeds in every eval) for
    each arm vs its model's base screen and vs the same model's uniform arm. This measures
    evaluation noise only; training-seed variance is not estimated (single runs).

The base model of each run is its screen run, screen-<model name lowercased>.
"""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-v2")
ZONES = (("trivial", 0.9, 1.01), ("learnable", 0.15, 0.9), ("hard", -0.01, 0.15))


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def arm_label(config):
    """Arm name plus any non-default knobs (overlong masking, exploration, learning rate)."""
    label = config.get("arm", "?")
    if config.get("mask_truncated"):
        label += "+mask"
    if config.get("sel_exploration", 0.1) != 0.1:
        label += f"+eps{config['sel_exploration']:g}"
    if config.get("lr", 2e-5) != 2e-5:
        label += f"+lr{config['lr']:g}"
    return label


def read_rows(eval_dir: Path, cap=None):
    """(cell, task, correct, n_tokens); with cap, correctness within the first `cap` tokens."""
    rows = []
    for path in sorted((eval_dir / "chunks").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            for line in stream:
                if line.strip():
                    r = json.loads(line)
                    correct = r["correct"]
                    if cap is not None and r["n_tokens"] > cap:
                        correct = r["correct_at_cap"][str(cap)]
                    rows.append((r["cell"], r["task_id"], float(correct), r["n_tokens"]))
    return rows


def puzzle_means(rows):
    """{cell: {task_id: mean correctness over samples}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for cell, task, correct, _ in rows:
        acc[cell][task].append(correct)
    return {c: {t: sum(v) / len(v) for t, v in tasks.items()} for c, tasks in acc.items()}


def macro(means, cells):
    vals = [np.mean(list(means[c].values())) for c in cells if c in means and means[c]]
    return float(np.mean(vals)) if vals else None


def paired_bootstrap(a, b, cells, reps=4000, seed=0):
    """Macro(a) - macro(b) over `cells`, resampling puzzles within cells (paired by task)."""
    rng = np.random.default_rng(seed)
    diffs = []
    for c in cells:
        if c not in a or c not in b:
            continue
        ids = sorted(set(a[c]) & set(b[c]))
        if ids:
            diffs.append(np.array([a[c][i] - b[c][i] for i in ids]))
    if not diffs:
        return None
    point = float(np.mean([d.mean() for d in diffs]))
    boot = np.zeros(reps)
    for d in diffs:
        idx = rng.integers(0, len(d), size=(reps, len(d)))
        boot += d[idx].mean(axis=1)
    boot /= len(diffs)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(diff=point, lo=float(lo), hi=float(hi), p_le0=float((boot <= 0).mean()))


def zones_of(base_means, cells):
    out = {}
    for name, lo, hi in ZONES:
        out[name] = [c for c in cells if c in base_means and lo <= macro(base_means, [c]) < hi]
    return out


def screen_name(model):
    return "screen-" + model.split("/")[-1].lower()


def dynamics(rows, base_zone, group, n_windows=5):
    """Training-side statistics, overall and in equal-token windows."""
    if not rows:
        return {}
    total = rows[-1]["tokens"]

    def summarize(chunk):
        prompts = sum(sum(r["sampled"].values()) for r in chunk)
        step_tokens = sum(r["step_tokens"] for r in chunk)
        learnable = sum(
            n for r in chunk for c, n in r["sampled"].items() if base_zone.get(c) == "learnable"
        )
        ent = []
        for r in chunk:
            p = np.array([v for v in r["probs"].values() if v > 0])
            ent.append(math.exp(-(p * np.log(p)).sum()))
        return dict(
            steps=len(chunk),
            informative=sum(r["informative_groups"] for r in chunk) / max(1, prompts),
            grad_token_frac=sum(r["trained_tokens"] for r in chunk) / max(1, step_tokens),
            reward=float(np.mean([r["reward"] for r in chunk])),
            capped=float(np.mean([r["capped"] for r in chunk])),
            mean_len=step_tokens / max(1, prompts * group),
            base_learnable_share=learnable / max(1, prompts),
            eff_cells=float(np.mean(ent)),
            sec_per_step=float(np.mean([r["gen_seconds"] + r["train_seconds"] for r in chunk])),
        )

    windows = []
    for k in range(n_windows):
        lo, hi = total * k / n_windows, total * (k + 1) / n_windows
        chunk = [r for r in rows if lo < r["tokens"] <= hi]
        if chunk:
            windows.append(dict(upto_mtok=hi / 1e6, **summarize(chunk)))
    return dict(overall=summarize(rows), windows=windows)


def run_report(run: Path, screens: dict, eval_set_order: dict, screens_12k: dict):
    config = load_json(run / "config.json") or {}
    log = {row["step"]: row for row in load_jsonl(run / "train_log.jsonl")}  # dedupe resumes
    rows = [log[k] for k in sorted(log)]
    train_names = sorted(config.get("train_cells", []))
    model = config.get("model", "?")
    base = screens.get(screen_name(model))
    base_12k = screens_12k.get(screen_name(model))
    base_dir = SCRATCH / "runs" / screen_name(model) / "eval" if base else None
    out = dict(
        run=run.name,
        arm=arm_label(config),
        model=model,
        gpu=config.get("gpu"),
        steps=rows[-1]["step"] if rows else 0,
        mtok=(rows[-1]["tokens"] if rows else 0) / 1e6,
        done=(run / "DONE").exists(),
    )
    all_cells = sorted(eval_set_order)
    ood_names = [c for c in all_cells if c not in set(train_names)]
    base_zone = {}
    if base:
        for zone, cells in zones_of(base, all_cells).items():
            for c in cells:
                base_zone[c] = zone
    out["dynamics"] = dynamics(rows, base_zone, config.get("group", 8))

    # Learning curve from the periodic evals (first k puzzles per cell); step 0 = base screen
    # restricted to the same puzzles.
    curve = []
    for path in sorted((run / "eval").glob("step_*/summary.json")):
        step = int(path.parent.name.split("_")[1])
        means = puzzle_means(read_rows(path.parent))
        point = dict(step=step, mtok=log.get(step, {}).get("tokens", 0) / 1e6)
        point.update(train=macro(means, train_names), ood=macro(means, ood_names))
        k = len(next(iter(means.values())))
        if base_12k and config.get("cap") == 12288:
            ref = base_12k
            sub = {c: {t: ref[c][t] for t in eval_set_order[c][:k] if t in ref[c]} for c in ref}
            point.update(base_train=macro(sub, train_names), base_ood=macro(sub, ood_names))
        curve.append(point)
    out["curve"] = curve

    final_dir = run / "eval" / "final"
    if (final_dir / "summary.json").exists():
        final_rows = read_rows(final_dir)
        means = puzzle_means(final_rows)
        out["final"] = dict(
            train=macro(means, train_names),
            ood=macro(means, ood_names),
            capped=load_json(final_dir / "summary.json")["cells"],
        )
        summary = out["final"].pop("capped")
        out["final"]["capped"] = float(np.mean([c["capped"] for c in summary.values()]))
        out["final"]["mean_tokens"] = float(np.mean([r[3] for r in final_rows]))
        # Macro accuracy within shorter budgets (prefix-scored), train cells only.
        for cap in (4096, 8192, 12288):
            capped_means = puzzle_means(read_rows(final_dir, cap=cap))
            out["final"][f"train_at_{cap // 1024}k"] = macro(capped_means, train_names)
            if base_dir is not None:
                base_capped = puzzle_means(read_rows(base_dir, cap=cap))
                out["final"][f"base_train_at_{cap // 1024}k"] = macro(base_capped, train_names)
        out["final"]["per_cell"] = {c: round(macro(means, [c]), 4) for c in sorted(means)}
        out["_means"] = means
        if base:
            out["final"]["zones"] = {
                zone: macro(means, [c for c in train_names if base_zone.get(c) == zone])
                for zone, _, _ in ZONES
            }
            out["vs_base"] = dict(
                train=paired_bootstrap(means, base, train_names),
                ood=paired_bootstrap(means, base, ood_names),
                **{
                    f"train_{zone}": paired_bootstrap(
                        means, base, [c for c in train_names if base_zone.get(c) == zone]
                    )
                    for zone, _, _ in ZONES
                },
            )
    return out


def fmt(value, spec="{:.3f}"):
    return spec.format(value) if isinstance(value, (int, float)) else "-"


def ci(result):
    if not result:
        return "-"
    return f"{result['diff']:+.3f} [{result['lo']:+.3f},{result['hi']:+.3f}]"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="*", default=None, help="Run dir names (default: all v2-*)")
    p.add_argument("--eval-set", type=Path, default=SCRATCH / "space" / "eval_v1.jsonl")
    p.add_argument("--out", type=Path, default=SCRATCH / "report.json")
    args = p.parse_args()

    eval_set_order = defaultdict(list)
    for line in args.eval_set.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            eval_set_order[item["cell"]].append(item["id"])

    screens, screens_12k = {}, {}
    for screen in sorted((SCRATCH / "runs").glob("screen-*")):
        if (screen / "eval" / "summary.json").exists():
            screens[screen.name] = puzzle_means(read_rows(screen / "eval"))
            # Base correctness within the training cap, to compare with periodic evals.
            screens_12k[screen.name] = puzzle_means(read_rows(screen / "eval", cap=12288))

    runs = (
        [SCRATCH / "runs" / r for r in args.runs]
        if args.runs
        else sorted(p for p in (SCRATCH / "runs").glob("v2-*") if p.is_dir())
    )
    reports = [
        run_report(r, screens, eval_set_order, screens_12k)
        for r in runs
        if (r / "train_log.jsonl").exists()
    ]

    # Paired comparison against the uniform arm of the same model.
    # Same-model, same-learning-rate uniform arm is the reference.
    def lr_of(r):
        return load_json(SCRATCH / "runs" / r["run"] / "config.json").get("lr")

    uniform = {
        (r["model"], lr_of(r)): r
        for r in reports
        if r["arm"].split("+")[0] == "uniform" and "_means" in r
    }
    for r in reports:
        u = uniform.get((r["model"], lr_of(r)))
        if u and r is not u and "_means" in r:
            config = load_json(SCRATCH / "runs" / r["run"] / "config.json")
            train_names = sorted(config["train_cells"])
            ood = [c for c in eval_set_order if c not in set(train_names)]
            r["vs_uniform"] = dict(
                train=paired_bootstrap(r["_means"], u["_means"], train_names),
                ood=paired_bootstrap(r["_means"], u["_means"], ood),
            )
    for r in reports:
        r.pop("_means", None)
    args.out.write_text(json.dumps(reports, indent=2))

    for name, means in screens.items():
        cells = sorted(means)
        print(f"{name}: macro over {len(cells)} cells = {macro(means, cells):.3f}")
    header = f"{'run':24s} {'arm':12s} {'steps':>5s} {'Mtok':>6s} {'inf':>6s} {'gradtok':>7s} "
    header += f"{'learn%':>6s} {'effK':>5s} {'s/step':>6s}"
    print(header)
    for r in reports:
        d = r["dynamics"].get("overall", {})
        print(
            f"{r['run']:24s} {r['arm']:12s} {r['steps']:5d} {r['mtok']:6.1f} "
            f"{fmt(d.get('informative'))} {fmt(d.get('grad_token_frac'), '{:7.3f}')} "
            f"{fmt(d.get('base_learnable_share'), '{:6.3f}')} {fmt(d.get('eff_cells'), '{:5.1f}')} "
            f"{fmt(d.get('sec_per_step'), '{:6.0f}')}"
        )
        for w in r["dynamics"].get("windows", []):
            print(
                f"    <= {w['upto_mtok']:5.1f}M  inf={w['informative']:.3f} "
                f"gradtok={w['grad_token_frac']:.3f} reward={w['reward']:.3f} "
                f"capped={w['capped']:.3f} learnable_share={w['base_learnable_share']:.3f} "
                f"effK={w['eff_cells']:.1f}"
            )
        for c in r["curve"]:
            print(
                f"    eval step {c['step']:4d} ({c['mtok']:.1f}M): train={fmt(c['train'])} "
                f"ood={fmt(c['ood'])} | base same puzzles @12k: train={fmt(c.get('base_train'))} "
                f"ood={fmt(c.get('base_ood'))}"
            )
        if "final" in r:
            f = r["final"]
            print(
                f"    FINAL train={fmt(f['train'])} ood={fmt(f['ood'])} "
                f"capped={fmt(f['capped'])} len={f['mean_tokens']:.0f} "
                f"zones={ {k: fmt(v) for k, v in f.get('zones', {}).items()} }"
            )
            caps = "  ".join(
                f"{k}k {fmt(f.get(f'train_at_{k}k'))} (base {fmt(f.get(f'base_train_at_{k}k'))})"
                for k in (4, 8, 12)
            )
            print(f"    train macro within budget: {caps}")
            if "vs_base" in r:
                vb = r["vs_base"]
                print(f"    vs base: train {ci(vb['train'])}  ood {ci(vb['ood'])}")
                print(
                    "    vs base by zone: "
                    + "  ".join(f"{z} {ci(vb[f'train_{z}'])}" for z, _, _ in ZONES)
                )
            if "vs_uniform" in r:
                vu = r["vs_uniform"]
                print(f"    vs uniform: train {ci(vu['train'])}  ood {ci(vu['ood'])}")


if __name__ == "__main__":
    main()
