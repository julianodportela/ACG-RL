"""Check paired response identities and compute cell-balanced, puzzle-level contrasts."""

import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("correct", "wrong", "capped", "invalid")


def panel_ids(path):
    cells = defaultdict(set)
    seen = set()
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row["id"] in seen:
            raise ValueError(f"Duplicate frozen ID in {path}")
        seen.add(row["id"])
        cells[row["cell"]].add(row["id"])
    return dict(cells)


def evaluation(folder, panel, samples, full_cap):
    """Load raw chunks or the exported compact table, rejecting partial or unpaired data."""
    summary = json.loads((folder / "summary.json").read_text())
    compact = folder / "rows.jsonl.gz"
    chunks = [compact] if compact.exists() else sorted((folder / "chunks").glob("*.jsonl.gz"))
    if set(summary["cells"]) != set(panel):
        raise ValueError(f"{folder}: summary cell set differs from the frozen panel")
    caps = sorted([*(int(c) for c in summary["macro_acc_at_cap"]), full_cap])
    if len(set(caps)) != len(caps) or caps[-1] != full_cap:
        raise ValueError(f"{folder}: incompatible token budgets")
    seen = set()
    scores = {cap: {cell: Counter() for cell in panel} for cap in caps}
    categories = {cap: {cell: Counter() for cell in panel} for cap in caps}
    terminal = {kind: {cell: Counter() for cell in panel} for kind in KINDS}
    lengths, hit_limit = Counter(), Counter()
    for chunk in chunks:
        with gzip.open(chunk, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                cell, task, sample = r["cell"], r["task_id"], r["sample"]
                key = cell, task, sample
                if task not in panel.get(cell, ()) or sample not in range(samples) or key in seen:
                    raise ValueError(f"{folder}: unexpected or duplicate evaluation row {key}")
                seen.add(key)
                n, correct, kind = r["n_tokens"], r["correct"], r["outcome"]
                if not 0 <= n <= full_cap or kind not in KINDS or (kind == "correct") != correct:
                    raise ValueError(f"{folder}: inconsistent terminal score {key}")
                terminal[kind][cell][task] += 1
                lengths[cell] += n
                hit_limit[cell] += bool(r["capped"])
                for cap in caps:
                    if cap == full_cap:
                        acc, outcome = correct, kind
                    else:
                        acc = r["correct_at_cap"][str(cap)]
                        outcome = r.get("outcome_at_cap", {}).get(str(cap))
                        if n <= cap and acc != correct:
                            raise ValueError(f"{folder}: short completion changed score at {cap}")
                    scores[cap][cell][task] += int(acc)
                    if outcome is not None:
                        if outcome not in KINDS or (outcome == "correct") != acc:
                            raise ValueError(f"{folder}: inconsistent prefix outcome")
                        categories[cap][cell][outcome] += 1
    total = sum(len(ids) * samples for ids in panel.values())
    if (
        len(seen) != total
        or summary["rows"] != total
        or sum(lengths.values()) != summary["completion_tokens"]
    ):
        raise ValueError(f"{folder}: missing responses or inconsistent total cost")
    for cell, ids in panel.items():
        n = len(ids) * samples
        meta = summary["cells"][cell]
        if n != meta["n"] or len(ids) != meta["puzzles"]:
            raise ValueError(f"{folder}: incorrect denominator for {cell}")
        for cap in caps:
            observed = sum(scores[cap][cell].values()) / n
            reference = meta["acc"] if cap == full_cap else meta["acc_at_cap"][str(cap)]
            if abs(reference - observed) > 1e-10:
                raise ValueError(f"{folder}: summary disagrees with raw rows for {cell} at {cap}")
    return dict(
        scores=scores,
        outcomes=categories,
        terminal=terminal,
        lengths=lengths,
        hit_limit=hit_limit,
        samples=samples,
        caps=caps,
        panel=panel,
        rows=total,
    )


def describe(ev, cells, cap):
    count = sum(len(ev["panel"][c]) * ev["samples"] for c in cells)
    cell_correct = {c: sum(ev["scores"][cap][c].values()) for c in cells}
    acc = math.fsum(
        v / (len(ev["panel"][c]) * ev["samples"]) for c, v in cell_correct.items()
    ) / len(cells)
    kinds = sum((ev["outcomes"][cap][c] for c in cells), Counter())
    return dict(
        correct=sum(cell_correct.values()),
        attempts=count,
        accuracy=acc,
        cell_correct=cell_correct,
        outcomes={k: kinds[k] for k in KINDS} if sum(kinds.values()) == count else None,
        mean_completion_tokens=sum(ev["lengths"][c] for c in cells) / count,
        hit_generation_limit=sum(ev["hit_limit"][c] for c in cells),
    )


def contrast(
    terms, cells, cap, *, reps=4000, terminal_outcome=None, baseline_cap=None, clusters=None
):
    """Pair policies and budgets. Optionally resample whole puzzle structures within each cell."""
    import numpy as np

    rng = np.random.default_rng(0)
    boot, point = np.zeros(reps), 0.0
    ref = terms[0][1]
    if terminal_outcome is not None and any(cap != ev["caps"][-1] for _, ev in terms):
        raise ValueError("Terminal outcomes require the full generation budget")
    if baseline_cap is not None and (terminal_outcome is not None or baseline_cap >= cap):
        raise ValueError("Budget changes require accuracy and a smaller baseline cap")
    if clusters is not None:
        owners = {}
        for cell in cells:
            for task in ref["panel"][cell]:
                group = clusters[task]
                if owners.setdefault(group, cell) != cell:
                    raise ValueError("A bootstrap cluster spans more than one cell")
    for c in sorted(cells):
        ids = sorted(ref["panel"][c])
        d = np.zeros(len(ids))
        for weight, ev in terms:
            if ev["panel"][c] != ref["panel"][c] or ev["samples"] != ref["samples"]:
                raise ValueError(f"Unpaired samples in {c}")
            scores = (
                ev["scores"][cap] if terminal_outcome is None else ev["terminal"][terminal_outcome]
            )
            counts = np.array([scores[c][i] for i in ids])
            if baseline_cap is not None:
                counts -= [ev["scores"][baseline_cap][c][i] for i in ids]
            d += weight * (counts / ev["samples"])
        point += d.mean()
        if clusters is None:
            boot += d[rng.integers(0, len(d), size=(reps, len(d)))].mean(axis=1)
        else:
            labels = [clusters[i] for i in ids]
            _, indices, counts = np.unique(labels, return_inverse=True, return_counts=True)
            totals = np.bincount(indices, weights=d)
            draw = rng.integers(0, len(counts), size=(reps, len(counts)))
            boot += totals[draw].sum(axis=1) / counts[draw].sum(axis=1)
    lo, hi = np.percentile(boot / len(cells), [2.5, 97.5])
    return dict(estimate=float(point / len(cells)), lo=float(lo), hi=float(hi))


def cost(run, cfg):
    state = json.loads((run / "DONE").read_text())
    by_step = {}
    replayed = []
    for line in (run / "train_log.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["step"] in by_step:
            replayed.append(by_step[row["step"]])
        by_step[row["step"]] = row
    if set(by_step) != set(range(1, state["step"] + 1)):
        raise ValueError(f"{run}: training steps incomplete")
    rows = list(by_step.values())
    if any(
        row["tokens"] != by_step.get(step - 1, {}).get("tokens", 0) + row["step_tokens"]
        for step, row in by_step.items()
    ):
        raise ValueError(f"{run}: inconsistent cumulative token ledger after restart")
    tokens = sum(r["step_tokens"] for r in rows)
    prompts = sum(sum(r["sampled"].values()) for r in rows)
    trained = sum(r["trained_tokens"] for r in rows)
    if (
        tokens != state["tokens"]
        or trained != state["trained_tokens"]
        or prompts * cfg["group"] != state["samples"]
        or tokens < cfg["token_budget"]
    ):
        raise ValueError(f"{run}: train ledger disagrees with completed budget")
    return dict(
        tokens=tokens,
        target=cfg["token_budget"],
        trained_tokens=trained,
        rollout_steps=len(rows),
        optimizer_updates=sum(r["trained_tokens"] > 0 for r in rows),
        samples=state["samples"],
        mixed_groups=sum(r["informative_groups"] for r in rows) / prompts,
        generation_hours=math.fsum(r["gen_seconds"] for r in rows) / 3600,
        optimizer_hours=math.fsum(r["train_seconds"] for r in rows) / 3600,
        evaluation_completion_tokens=sum(e["tokens"] for e in state["evals"].values()),
        device=cfg["gpu"],
        replayed_logged_steps=len(replayed),
        replayed_logged_tokens=sum(r["step_tokens"] for r in replayed),
        replayed_logged_hours=math.fsum(r["gen_seconds"] + r["train_seconds"] for r in replayed)
        / 3600,
    )
