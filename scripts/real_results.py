#!/usr/bin/env python
"""Publish and replay the final evaluations of the real-data training runs.

  export  reads every run named in a design file from the run directories (config.json, cmd.txt, train_log.jsonl,
          the grade-3 finals under eval-g3/ and the grade-2 final dev evaluation under eval/final/), checks that every
          setting and arm is internally consistent, and writes runs.json, finals.jsonl.gz and grade2_dev.jsonl.gz next
          to the design file.
  report  recomputes every table from those files alone (CPU and NumPy only) and writes results.md and results.json;
          with --check it instead verifies that the committed files are reproduced exactly.

Accuracy is the mean over problems of the fraction of a problem's samples graded correct, in percent. Problems that
occur in the training pool of any run of a setting are dropped for the whole setting. Intervals are 95% percentile
bootstraps over problems of the seed-averaged per-problem difference: they cover problem sampling and evaluation
noise, not training-seed variance. The permutation p over runs is exact and two-sided and is given only when both arms
have at least two runs. A combined test permutes the arm labels of the runs within every row independently and uses
the mean of the per-row differences as its statistic (Monte Carlo with a fixed seed).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

GRADE = "acg-real-grade-3"
BOOT = 10_000
DRAWS = 2_000_000
SET_NAMES = {
    "math.dev": "MATH dev",
    "math.test": "MATH-500",
    "dscaler.dev": "DeepScaleR dev",
    "dscaler.test": "DeepScaleR test",
    "polaris.dev": "Polaris dev",
    "polaris.test": "Polaris test",
    "gsm8k.dev": "GSM8K dev",
    "gsm8k.test": "GSM8K test",
    "evalsets.aime24": "AIME 2024",
    "evalsets.aime25": "AIME 2025",
    "evalsets.amc23": "AMC 2023",
}
# Training settings that every run of a setting must share, and selector settings that every run of an arm must share.
CELL_KEYS = ("model", "revision", "group", "prompts_per_step", "step_tokens", "cap", "thinking", "train_temperature",
             "lora_r", "lora_alpha")
ARM_KEYS = ("arm", "lr", "overlong_penalty")
SELECTOR_KEYS = {"acg": ("alpha", "kappa", "top_frac"), "gpsacq": ("alpha", "kappa", "top_frac")}
PENALTY_KEYS = ("overlong_start", "overlong_after")
# real_train.py defaults for fields that configs written by earlier versions of the script do not record.
DEFAULTS = {"alpha": 1.0, "kappa": 1.0, "top_frac": 0.0, "overlong_penalty": 0.0, "overlong_start": 0.75,
            "overlong_after": 0}


def read_json(path):
    return json.loads(Path(path).read_text())


def dump_json(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def shorten(value, root: Path):
    """Absolute paths under the workspace become relative to it, recursively."""
    if isinstance(value, str) and value.startswith("/"):
        try:
            return str(Path(value).relative_to(root))
        except ValueError:
            return value
    if isinstance(value, list):
        return [shorten(v, root) for v in value]
    if isinstance(value, dict):
        return {k: shorten(v, root) for k, v in value.items()}
    return value


def design_members(design):
    """Yield (run, cell id, arm id); untrained models are yielded with arm None, once per cell that uses them."""
    for cell in design["cells"]:
        for arm in cell["arms"]:
            for run in arm["runs"]:
                yield run, cell["id"], arm["id"]
        if cell.get("base"):
            yield cell["base"], cell["id"], None


def fail(msg):
    raise SystemExit(f"error: {msg}")


# --------------------------------------------------------------------------------------------------------- export


def export_run(path: Path, root: Path, samples: int):
    summary = read_json(path / "eval-g3" / "summary.json")
    settings = summary["settings"]
    if settings["grade"] != GRADE or settings["samples"] != samples:
        fail(f"{path.name}: graded with {settings['grade']} / {settings['samples']} samples")
    meta = {"eval": shorten({k: v for k, v in summary.items() if k not in ("sets", "run")}, root), "sets": {}}
    config_path = path / "config.json"
    if config_path.exists():
        config = read_json(config_path)
        budget = config["token_budget"]
        cmd = path / "cmd.txt"
        if cmd.exists():
            found = re.search(r"--token-budget\s+(\S+)", cmd.read_text())
            if found and int(float(found.group(1))) != budget:
                meta["token_budget_config"] = budget
                meta["note"] = (f"config.json records the launch budget {budget}; the run was extended to "
                                f"{int(float(found.group(1)))} through cmd.txt, which resumes from the checkpoint "
                                "(the learning rate is constant, so the budget only sets where training stops)")
                budget = int(float(found.group(1)))
        lines = [line for line in (path / "train_log.jsonl").read_text().splitlines() if line.strip()]
        last = json.loads(lines[-1])
        meta.update(kind="trained", model=config["model"], revision=config["revision"],
                    dataset=Path(config["pool"]).parent.name, seed=config["seed"], lr=config["lr"],
                    token_budget=budget, tokens_trained=last["tokens"], steps=last["step"],
                    config=shorten(config, root))
    else:
        meta.update(kind="untrained", model=settings["model"], revision=settings["revision"])
    records = []
    for name, info in summary["sets"].items():
        file = path / "eval-g3" / "final" / f"{name}.jsonl.gz"
        raw = file.read_bytes()
        recs = [json.loads(line) for line in gzip.decompress(raw).decode("utf-8").splitlines() if line.strip()]
        ids = [r["id"] for r in recs]
        if len(set(ids)) != len(ids) or len(ids) != info["problems"]:
            fail(f"{path.name}/{name}: {len(ids)} records, {len(set(ids))} distinct, summary says {info['problems']}")
        if any(r["n"] != samples or not 0 <= r["k"] <= r["n"] for r in recs):
            fail(f"{path.name}/{name}: a record does not have {samples} samples")
        acc = sum(r["k"] for r in recs) / sum(r["n"] for r in recs)
        if abs(acc - info["acc"]) > 1e-9:
            fail(f"{path.name}/{name}: accuracy {acc} differs from the summary {info['acc']}")
        meta["sets"][name] = dict(acc=info["acc"], problems=info["problems"], samples=info["samples"],
                                  mean_tokens=info["mean_tokens"], capped=info["capped"],
                                  duplicates_of_training=sorted(info.get("duplicates_of_training", [])),
                                  file=str(file.relative_to(root)), sha256=hashlib.sha256(raw).hexdigest())
        for r in sorted(recs, key=lambda r: r["id"]):
            records.append({"run": path.name, "set": name, **r})
    return meta, records


def export_grade2(path: Path, root: Path, dev: str, samples: int):
    """The final dev evaluation made at the end of training (grader 2), kept for the grader comparison."""
    file = path / "eval" / "final" / "dev.jsonl.gz"
    raw = file.read_bytes()
    recs = [json.loads(line) for line in gzip.decompress(raw).decode("utf-8").splitlines() if line.strip()]
    ids = [r["id"] for r in recs]
    if len(set(ids)) != len(ids) or any(r["n"] != samples for r in recs):
        fail(f"{path.name}: the grade-2 dev evaluation repeats problems or has another sample count")
    meta = dict(set=dev, problems=len(recs), file=str(file.relative_to(root)), sha256=hashlib.sha256(raw).hexdigest())
    lines = [dict(run=path.name, set=dev, id=r["id"], k=r["k"], n=r["n"], tokens=r["tokens"])
             for r in sorted(recs, key=lambda r: r["id"])]
    return meta, lines


def write_gz(path: Path, records):
    """Deterministic gzip of JSON lines sorted by run, set and problem."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as f:
        for r in sorted(records, key=lambda r: (r["run"], r["set"], r["id"])):
            f.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    path.write_bytes(buf.getvalue())


def check_design(design, runs):
    seen = {}
    for run, cell, arm in design_members(design):
        if arm is not None:
            if run in seen:
                fail(f"{run} is listed twice ({seen[run]} and {cell}/{arm})")
            seen[run] = f"{cell}/{arm}"
            if runs[run]["kind"] != "trained":
                fail(f"{run} has no training config")
    for cell in design["cells"]:
        sets = [cell["dev"], cell["test"], *cell["extra"]]
        trained = [run for arm in cell["arms"] for run in arm["runs"]]
        configs = [{**DEFAULTS, **runs[run]["config"]} for run in trained]
        for key in CELL_KEYS:
            if len({json.dumps(c.get(key)) for c in configs}) != 1:
                fail(f"{cell['id']}: runs differ in {key}")
        if len({runs[run]["dataset"] for run in trained}) != 1:
            fail(f"{cell['id']}: runs differ in training data")
        budgets = {runs[run]["token_budget"] for run in trained}
        if len(budgets) != 1:
            fail(f"{cell['id']}: token budgets differ: {sorted(budgets)}")
        for run in trained:
            used, budget = runs[run]["tokens_trained"], runs[run]["token_budget"]
            if not budget <= used <= 1.02 * budget:
                fail(f"{run}: trained {used} tokens on a budget of {budget}")
            missing = [s for s in sets if s not in runs[run]["sets"]]
            if missing:
                fail(f"{run}: no final evaluation on {missing}")
        base = cell.get("base")
        if base and (runs[base]["kind"] != "untrained" or runs[base]["model"] != configs[0]["model"]):
            fail(f"{cell['id']}: {base} is not the untrained {configs[0]['model']}")
        lrs = set()
        for arm in cell["arms"]:
            arm_configs = [{**DEFAULTS, **runs[run]["config"]} for run in arm["runs"]]
            keys = (ARM_KEYS + SELECTOR_KEYS.get(arm_configs[0]["arm"], ())
                    + (PENALTY_KEYS if arm_configs[0]["overlong_penalty"] else ()))
            for key in keys:
                if len({json.dumps(c.get(key)) for c in arm_configs}) != 1:
                    fail(f"{cell['id']}/{arm['id']}: runs differ in {key}")
            seeds = [c["seed"] for c in arm_configs]
            if len(set(seeds)) != len(seeds):
                fail(f"{cell['id']}/{arm['id']}: repeated seed in {seeds}")
            if "lr" not in arm["id"]:
                lrs.add(arm_configs[0]["lr"])
            if bool(arm_configs[0]["overlong_penalty"]) != ("pen" in arm["id"]):
                fail(f"{cell['id']}/{arm['id']}: the arm name and the overlong penalty disagree")
        if len(lrs) != 1:
            fail(f"{cell['id']}: learning rates differ across arms: {sorted(lrs)}")
        caps = {runs[run]["eval"]["settings"]["cap"] for run in trained + ([base] if base else [])}
        if len(caps) != 1:
            fail(f"{cell['id']}: evaluation caps differ: {sorted(caps)}")


def export(args):
    design_path = Path(args.design)
    design = read_json(design_path)
    root = Path(args.runs).absolute().parent if args.workspace is None else Path(args.workspace).absolute()
    runs, records = {}, []
    for run, _, _ in design_members(design):
        if run not in runs:
            runs[run], recs = export_run(Path(args.runs).absolute() / run, root, design["samples"])
            records.extend(recs)
    for run, cell, arm in design_members(design):
        runs[run].setdefault("settings", []).append(cell)
        if arm is not None:
            runs[run]["arm"] = arm
    check_design(design, runs)
    cells = {c["id"]: c for c in design["cells"]}
    old = []
    for run, cell, arm in design_members(design):
        if arm is not None:
            meta, lines = export_grade2(Path(args.runs).absolute() / run, root, cells[cell]["dev"], design["samples"])
            runs[run]["grade2_dev"] = dict(meta, grade=runs[run]["config"]["grade"])
            old.extend(lines)
    out = design_path.parent
    (out / "runs.json").write_text(dump_json({"grade": GRADE, "runs": dict(sorted(runs.items()))}))
    write_gz(out / "finals.jsonl.gz", records)
    write_gz(out / "grade2_dev.jsonl.gz", old)
    print(f"exported {len(runs)} runs, {len(records)} grade-3 problem records and {len(old)} grade-2 dev records to {out}")


# --------------------------------------------------------------------------------------------------------- report


def rng_for(*parts):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:8], "little"))


def splits(a, b):
    """Mean difference (second group minus first) for every way of relabelling the pooled runs."""
    pooled = np.concatenate([a, b])
    out = []
    for idx in itertools.combinations(range(len(pooled)), len(b)):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        out.append(pooled[mask].mean() - pooled[~mask].mean())
    return np.array(out)


class Data:
    def __init__(self, folder: Path):
        self.design = read_json(folder / "design.json")
        self.runs = read_json(folder / "runs.json")["runs"]
        self.cells = {c["id"]: c for c in self.design["cells"]}
        self.labels = self.design["labels"]
        self.finals, self.len3, self.grade2, self.len2 = {}, {}, {}, {}
        dev_sets = {c["dev"] for c in self.design["cells"]}
        with gzip.open(folder / "finals.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                self.finals.setdefault((r["run"], r["set"]), {})[r["id"]] = r["k"] / r["n"]
                if r["set"] in dev_sets:
                    self.len3.setdefault((r["run"], r["set"]), {})[r["id"]] = r["tokens"]
        if (folder / "grade2_dev.jsonl.gz").exists():
            with gzip.open(folder / "grade2_dev.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self.grade2.setdefault((r["run"], r["set"]), {})[r["id"]] = r["k"] / r["n"]
                    self.len2.setdefault((r["run"], r["set"]), {})[r["id"]] = r["tokens"]
        self._problems = {}

    def problems(self, cell, s):
        key = (cell["id"], s)
        if key not in self._problems:
            members = [run for arm in cell["arms"] for run in arm["runs"]] + ([cell["base"]] if cell.get("base") else [])
            have = [run for run in members if (run, s) in self.finals]
            ids = set.intersection(*(set(self.finals[(run, s)]) for run in have))
            drop = set().union(*(set(self.runs[run]["sets"][s]["duplicates_of_training"]) for run in have))
            self._problems[key] = (sorted(ids - drop), len(ids & drop))
        return self._problems[key][0]

    def arm_runs(self, cell, arm_id):
        return next(arm["runs"] for arm in cell["arms"] if arm["id"] == arm_id)

    def matrix(self, runs, s, ids):
        return np.array([[self.finals[(run, s)][i] for i in ids] for run in runs])


def compare(data, cell, s, b, a):
    ids = data.problems(cell, s)
    mb, ma = data.matrix(data.arm_runs(cell, b), s, ids), data.matrix(data.arm_runs(cell, a), s, ids)
    vb, va = 100 * mb.mean(1), 100 * ma.mean(1)
    diff = mb.mean(0) - ma.mean(0)
    rng = rng_for(cell["id"], s, b, a)
    boot = np.concatenate([100 * diff[rng.integers(0, len(diff), (BOOT // 10, len(diff)))].mean(1) for _ in range(10)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out = dict(b=b, a=a, diff=round(float(vb.mean() - va.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
               wins=int(sum(x > y for x in vb for y in va)), pairs=len(vb) * len(va), p=None)
    if len(vb) > 1 and len(va) > 1:
        obs = abs(vb.mean() - va.mean())
        out["p"] = round(float(np.mean(np.abs(splits(va, vb)) >= obs - 1e-9)), 4)
    return out


def arm_stats(data, cell, s, runs):
    ids = data.problems(cell, s)
    vals = 100 * data.matrix(runs, s, ids).mean(1)
    return dict(runs={run: round(float(v), 4) for run, v in zip(runs, vals, strict=True)}, mean=round(float(vals.mean()), 4),
                sd=round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else None)


def pick(data, cell, cands):
    """The candidate arm with the highest mean dev accuracy (the first one on ties)."""
    ids = data.problems(cell, cell["dev"])
    means = [data.matrix(data.arm_runs(cell, c), cell["dev"], ids).mean() for c in cands]
    return cands[int(np.argmax(means))]


def analysis(data, an):
    rows = []
    for row in an["rows"]:
        cell = data.cells[row["cell"]]
        a, b = pick(data, cell, row["a"]), pick(data, cell, row["b"])
        out = dict(cell=cell["id"], a=a, b=b, runs_a=len(data.arm_runs(cell, a)), runs_b=len(data.arm_runs(cell, b)))
        for which in ("dev", "test"):
            s = cell[which]
            ids = data.problems(cell, s)
            va = 100 * data.matrix(data.arm_runs(cell, a), s, ids).mean(1)
            vb = 100 * data.matrix(data.arm_runs(cell, b), s, ids).mean(1)
            out[which] = dict(a=round(float(va.mean()), 4), b=round(float(vb.mean()), 4),
                              diff=round(float(vb.mean() - va.mean()), 4), va=va, vb=vb)
        rows.append(out)
    result = dict(id=an["id"], title=an["title"], note=an.get("note", ""), rows=rows)
    for which in ("dev", "test"):
        diffs = np.array([r[which]["vb"].mean() - r[which]["va"].mean() for r in rows])
        obs = diffs.mean()
        rng = rng_for(an["id"], which)
        total = np.zeros(DRAWS)
        for r in rows:
            vals = splits(r[which]["va"], r[which]["vb"])
            total += vals[rng.integers(0, len(vals), DRAWS)]
        total /= len(rows)
        result[which] = dict(ahead=int((diffs > 0).sum()), rows=len(rows), mean_diff=round(float(obs), 4),
                             p_two_sided=round(float(np.mean(np.abs(total) >= abs(obs) - 1e-9)), 7),
                             p_one_sided=round(float(np.mean(total >= obs - 1e-9)), 7))
    for r in rows:
        for which in ("dev", "test"):
            r[which].pop("va"), r[which].pop("vb")
    return result


def grader_check(data, analyses):
    """Dev accuracy under grader 2 (the evaluation at the end of training) against grader 3, on shared problems."""
    acc, per_run, comparisons = {}, [], []
    same = total = 0
    for cell in data.design["cells"]:
        dev = cell["dev"]
        trained = [run for arm in cell["arms"] for run in arm["runs"]]
        ids = [i for i in data.problems(cell, dev) if all(i in data.grade2[(run, dev)] for run in trained)]
        for arm in cell["arms"]:
            for run in arm["runs"]:
                for grade, table in ((2, data.grade2), (3, data.finals)):
                    acc[(cell["id"], run, grade)] = 100 * float(np.mean([table[(run, dev)][i] for i in ids]))
                per_run.append(dict(run=run, cell=cell["id"], arm=arm["id"], problems=len(ids),
                                    grade2=round(acc[(cell["id"], run, 2)], 4), grade3=round(acc[(cell["id"], run, 3)], 4)))
                same += sum(data.len2[(run, dev)][i] == data.len3[(run, dev)][i] for i in ids)
                total += len(ids)

    def diff(cell_id, b, a, grade):
        cell = data.cells[cell_id]
        return (np.mean([acc[(cell_id, r, grade)] for r in data.arm_runs(cell, b)])
                - np.mean([acc[(cell_id, r, grade)] for r in data.arm_runs(cell, a)]))

    for cell in data.design["cells"]:
        for b, a in cell["compare"]:
            comparisons.append(dict(cell=cell["id"], b=b, a=a, grade2=round(float(diff(cell["id"], b, a, 2)), 4),
                                    grade3=round(float(diff(cell["id"], b, a, 3)), 4)))
    rows_by_analysis, pairs = [], {}
    for an in analyses:
        rows = []
        for r in an["rows"]:
            row = dict(cell=r["cell"], a=r["a"], b=r["b"], grade2=round(float(diff(r["cell"], r["b"], r["a"], 2)), 4),
                       grade3=round(float(diff(r["cell"], r["b"], r["a"], 3)), 4))
            rows.append(row)
            pairs[(r["cell"], r["b"], r["a"])] = row
        rows_by_analysis.append(dict(id=an["id"], title=an["title"], rows=rows))
    changes = np.array([r["grade3"] - r["grade2"] for r in per_run])
    flipped = [c for c in comparisons if np.sign(c["grade2"]) != np.sign(c["grade3"])]
    return dict(pairs_compared=total, same_lengths=round(same / total, 4), change_mean=round(float(changes.mean()), 4),
                change_min=round(float(changes.min()), 4), change_max=round(float(changes.max()), 4),
                analyses=rows_by_analysis, acg_uniform=len(pairs),
                acg_uniform_flipped=int(sum(np.sign(r["grade2"]) != np.sign(r["grade3"]) for r in pairs.values())),
                comparisons=comparisons, flipped=flipped, per_run=per_run)


def grader_markdown(data, g):
    L = data.labels
    md = ["## Grader 2 against grader 3 (dev sets)", "",
          "The dev evaluations made at the end of training used grader 2 (`acg-real-grade-2`) with the same sampling "
          "protocol and the same per-problem seeds (`grade2_dev.jsonl.gz`). They are compared here with the grade-3 "
          "evaluations on the problems both contain (MATH dev lost 4 problems to the training-overlap fix). The grade-3 "
          f"answers were regenerated, not re-graded: {100 * g['same_lengths']:.1f}% of the {g['pairs_compared']:,} "
          "run-problem pairs received identical response lengths. Per-run dev accuracy changed by "
          f"{g['change_mean']:+.2f} points on average (from {g['change_min']:+.2f} to {g['change_max']:+.2f}).", ""]
    for an in g["analyses"]:
        rows = an["rows"]
        md += [f"### {an['title']}", "",
               "| Setting | Uniform arm | ACG arm | Dev difference, grader 2 | Dev difference, grader 3 |",
               "|---|---|---|---:|---:|"]
        md += [f"| {data.cells[r['cell']]['name']} | {L[r['a']]} | {L[r['b']]} | {r['grade2']:+.2f} | {r['grade3']:+.2f} |"
               for r in rows]
        md += ["", f"Mean difference {np.mean([r['grade2'] for r in rows]):+.2f} under grader 2 and "
               f"{np.mean([r['grade3'] for r in rows]):+.2f} under grader 3; ACG ahead in "
               f"{sum(r['grade2'] > 0 for r in rows)} and {sum(r['grade3'] > 0 for r in rows)} of {len(rows)} rows.", ""]
    flips = g["acg_uniform_flipped"]
    md += [("None" if flips == 0 else str(flips)) + f" of the {g['acg_uniform']} distinct ACG − uniform comparisons above "
           + ("changes" if flips == 0 else "change") + " sign between the graders. Across all "
           f"{len(g['comparisons'])} comparisons in the settings tables, "
           f"{len(g['flipped'])} change sign"
           + (", each within "
              f"{max(max(abs(c['grade2']), abs(c['grade3'])) for c in g['flipped']):.2f} points of zero under both graders:"
              if g["flipped"] else "."), ""]
    md += [f"- {data.cells[c['cell']]['name']}: {L[c['b']]} − {L[c['a']]}, {c['grade2']:+.2f} under grader 2 and "
           f"{c['grade3']:+.2f} under grader 3" for c in g["flipped"]]
    md += ["", "| Run | Setting | Arm | Problems | Grader 2 | Grader 3 | Change |", "|---|---|---|---:|---:|---:|---:|"]
    md += [f"| {r['run']} | {data.cells[r['cell']]['name']} | {L[r['arm']]} | {r['problems']} | {r['grade2']:.2f} | "
           f"{r['grade3']:.2f} | {r['grade3'] - r['grade2']:+.2f} |" for r in g["per_run"]]
    return md + [""]


def lengths(data, runs, s):
    """Mean response tokens and capped share (percent) on a set, averaged over runs."""
    tokens = np.mean([data.runs[run]["sets"][s]["mean_tokens"] for run in runs])
    capped = 100 * np.mean([data.runs[run]["sets"][s]["capped"] for run in runs])
    return f"{tokens:.0f} | {capped:.1f}%"


def fmt_p(p):
    if p == 0:
        return f"< {1 / DRAWS:.0e}"
    return f"{p:.1e}" if p < 0.001 else f"{p:.4f}"


def fmt_diff(c):
    text = f"{c['diff']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}], {c['wins']}/{c['pairs']}"
    return text + (f", p {c['p']:.3f}" if c["p"] is not None else "")


def build(folder: Path):
    data = Data(folder)
    L = data.labels
    md = [
        "# Real-data final evaluations",
        "",
        "Generated by `scripts/real_results.py report` from `design.json`, `runs.json`, `finals.jsonl.gz` and "
        "`grade2_dev.jsonl.gz`; do not edit by hand. Grader `acg-real-grade-3`; 16 samples per problem at temperature 0.6, top-p 0.95, non-thinking, "
        "answer cap 4096 tokens (GSM8K 1024). Accuracy is in percent. Dev tokens and dev capped are the mean response "
        "length and the share of responses that hit the cap on the dev set.",
        "",
        "Differences are the second arm minus the first, in points, with a 95% bootstrap interval over problems "
        "(evaluation noise only), then pairwise run wins, then the exact two-sided permutation p over runs when both arms "
        "have at least two runs. Training-seed variance enters only through the runs of an arm.",
        "",
        "## Combined tests",
        "",
    ]
    results = dict(grade=GRADE, samples=data.design["samples"], analyses=[], cells={})
    for an in data.design["analyses"]:
        res = analysis(data, an)
        results["analyses"].append(res)
        md += [f"### {res['title']}", "", res["note"], "",
               "| Setting | Uniform arm (runs) | ACG arm (runs) | Dev: uniform | Dev: ACG | Dev: difference | "
               "Test: uniform | Test: ACG | Test: difference |",
               "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in res["rows"]:
            md.append(f"| {data.cells[r['cell']]['name']} | {L[r['a']]} ({r['runs_a']}) | {L[r['b']]} ({r['runs_b']}) | "
                      f"{r['dev']['a']:.2f} | {r['dev']['b']:.2f} | {r['dev']['diff']:+.2f} | "
                      f"{r['test']['a']:.2f} | {r['test']['b']:.2f} | {r['test']['diff']:+.2f} |")
        md.append("")
        for which in ("dev", "test"):
            t = res[which]
            md.append(f"**{which.capitalize()}:** ACG ahead in {t['ahead']} of {t['rows']} rows; mean difference "
                      f"{t['mean_diff']:+.2f} points; stratified permutation p = {fmt_p(t['p_two_sided'])} two-sided, "
                      f"{fmt_p(t['p_one_sided'])} one-sided ({DRAWS:,} Monte Carlo draws).")
            md.append("")
    if data.grade2:
        results["grader_check"] = grader_check(data, results["analyses"])
        md += grader_markdown(data, results["grader_check"])
    md += ["## Settings", ""]
    for cell in data.design["cells"]:
        sets = [cell["dev"], cell["test"], *cell["extra"]]
        cres = dict(name=cell["name"], sets={})
        md += [f"### {cell['name']}", ""]
        counts = []
        for s in sets:
            ids = data.problems(cell, s)
            dropped = data._problems[(cell["id"], s)][1]
            counts.append(f"{SET_NAMES[s]} {len(ids)}" + (f" ({dropped} training duplicates dropped)" if dropped else ""))
            cres["sets"][s] = dict(problems=len(ids), dropped=dropped, arms={}, comparisons=[])
        md += ["Problems: " + ", ".join(counts) + ".", ""]
        md += ["| Arm | Runs | " + " | ".join(SET_NAMES[s] for s in sets) + " | Dev tokens | Dev capped |",
               "|---|---:|" + "---:|" * (len(sets) + 2)]
        if cell.get("base"):
            vals = []
            for s in sets:
                st = arm_stats(data, cell, s, [cell["base"]])
                cres["sets"][s]["untrained"] = st["mean"]
                vals.append(f"{st['mean']:.2f}")
            md.append("| Untrained model | – | " + " | ".join(vals) + " | " + lengths(data, [cell["base"]], cell["dev"]) + " |")
        for arm in cell["arms"]:
            vals = []
            for s in sets:
                st = arm_stats(data, cell, s, arm["runs"])
                cres["sets"][s]["arms"][arm["id"]] = st
                vals.append(f"{st['mean']:.2f}" + (f" ± {st['sd']:.2f}" if st["sd"] is not None else ""))
            md.append(f"| {L[arm['id']]} | {len(arm['runs'])} | " + " | ".join(vals) + " | "
                      + lengths(data, arm["runs"], cell["dev"]) + " |")
        md += ["", "| Comparison | " + " | ".join(SET_NAMES[s] for s in sets) + " |", "|---|" + "---|" * len(sets)]
        for b, a in cell["compare"]:
            cells_txt = []
            for s in sets:
                c = compare(data, cell, s, b, a)
                cres["sets"][s]["comparisons"].append(c)
                cells_txt.append(fmt_diff(c))
            md.append(f"| {L[b]} − {L[a]} | " + " | ".join(cells_txt) + " |")
        md += ["", "| Run | Arm | Seed | Tokens trained | Steps | " + " | ".join(SET_NAMES[s] for s in sets) + " |",
               "|---|---|---:|---:|---:|" + "---:|" * len(sets)]
        for arm in cell["arms"]:
            for run in arm["runs"]:
                meta = data.runs[run]
                vals = [f"{cres['sets'][s]['arms'][arm['id']]['runs'][run]:.2f}" for s in sets]
                md.append(f"| {run} | {L[arm['id']]} | {meta['seed']} | {meta['tokens_trained']:,} | {meta['steps']} | "
                          + " | ".join(vals) + " |")
        md.append("")
        results["cells"][cell["id"]] = cres
    return "\n".join(md), dump_json(results)


def report(args):
    folder = Path(args.folder)
    md, js = build(folder)
    if args.check:
        bad = [name for name, text in (("results.md", md), ("results.json", js))
               if not (folder / name).exists() or (folder / name).read_text() != text]
        if bad:
            print(f"not reproduced: {', '.join(bad)}")
            sys.exit(1)
        print("results.md and results.json reproduced exactly")
        return
    (folder / "results.md").write_text(md)
    (folder / "results.json").write_text(js)
    print(f"wrote {folder / 'results.md'} and {folder / 'results.json'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="collect runs.json and finals.jsonl.gz from the run directories")
    e.add_argument("--runs", required=True, help="directory holding the run directories")
    e.add_argument("--design", required=True, help="design.json; outputs are written next to it")
    e.add_argument("--workspace", help="root that recorded paths are made relative to (default: parent of --runs)")
    e.set_defaults(func=export)
    r = sub.add_parser("report", help="recompute results.md and results.json from the published files")
    r.add_argument("folder", help="folder holding design.json, runs.json and finals.jsonl.gz")
    r.add_argument("--check", action="store_true", help="verify the committed results instead of writing them")
    r.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
