"""Audit symbol and position relabelings of the frozen transfer and feedback puzzles."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path

from v2_closeout import ci, verified_unpack
from v2_transfer_design import sha
from v2_transfer_results import record, write_atomic

from acg_rl.tasks import Clue, Task
from acg_rl.v2.evidence import contrast, evaluation, panel_ids
from acg_rl.v2.space import load_eval_set, parse_cell

SAVED = {
    f"{size}-{arm}": f"v2-{size}-lr5e5-{arm}"
    for size in ("8b", "14b")
    for arm in ("uniform", "joint_lr")
}


def equivalent_ids(task):
    """Enumerate the exact puzzle-ID orbit under global symbol and position permutations."""
    config = task.config
    ids = set()
    orders = list(itertools.permutations(range(config.length)))
    for rename in itertools.permutations(range(config.symbols)):
        for order in orders:
            clues = tuple(
                Clue(tuple(rename[c.guess[i]] for i in order), c.exact, c.misplaced)
                for c in task.clues
            )
            answer = tuple(rename[task.answer[i]] for i in order)
            ids.add(Task(config, clues, answer).id)
    return ids


def domain(name):
    c = parse_cell(name)
    return c.length, c.symbols, c.repeats


def sensitivity(evaluations, eligible):
    """Equal weight per original cell, using the fixed common subset in all four runs."""
    selected = {c: set(ids) for c, ids in eligible.items()}
    if not all(selected.values()):
        raise ValueError("A cell has no unexposed puzzles")
    result = dict(puzzles_per_cell={c: len(ids) for c, ids in selected.items()}, policies={})
    policies = {}
    for key, ev in evaluations.items():
        if any(not ids <= ev["panel"][c] for c, ids in selected.items()):
            raise ValueError(f"Missing a selected puzzle for {key}")
        policies[key] = dict(scores=ev["scores"], panel=selected, samples=ev["samples"])
        counts = {c: sum(ev["scores"][16384][c][i] for i in ids) for c, ids in selected.items()}
        result["policies"][key] = dict(
            correct=sum(counts.values()),
            attempts=sum(map(len, selected.values())) * ev["samples"],
            accuracy=math.fsum(
                counts[c] / (len(ids) * ev["samples"]) for c, ids in selected.items()
            )
            / len(selected),
        )
    differences = {}
    for size in ("8b", "14b"):
        joint, uniform = f"{size}-joint_lr", f"{size}-uniform"
        if joint in policies and uniform in policies:
            differences[size] = [(1, policies[joint]), (-1, policies[uniform])]
    result["contrasts"] = {k: contrast(terms, selected, 16384) for k, terms in differences.items()}
    if len(differences) == 2:
        terms = differences["14b"] + [(-w, ev) for w, ev in differences["8b"]]
        result["contrasts"]["14b minus 8b"] = contrast(terms, selected, 16384)
    result["complete"] = set(policies) == set(SAVED)
    return result


def audit(panels, history):
    design = json.loads((panels / "design.json").read_text())
    for name, digest in design["protected"].items():
        if sha(panels / f"{name}.jsonl") != digest:
            raise ValueError(f"Frozen {name} panel has changed")
    old = history / "space/eval_v1.jsonl"
    if sha(old) != design["old_sha256"]:
        raise ValueError("Historical evaluation panel has changed")
    old_ids = {json.loads(line)["id"] for line in old.read_text().splitlines()}
    run_ids, train_domains = {}, set()
    for journal in sorted((history / "runs").glob("v2-*/rollout_outcomes.jsonl.gz")):
        with gzip.open(journal, "rt") as stream:
            ids, cells = set(), set()
            for row in map(json.loads, stream):
                ids.add(row["task_id"])
                cells.add(row["cell"])
        run_ids[journal.parent.name] = ids
        train_domains.update(map(domain, cells))
    train_ids = set.union(*run_ids.values())
    digest = hashlib.sha256("\n".join(sorted(train_ids)).encode()).hexdigest()
    if len(train_ids) != design["prior_unique_ids"] or digest != design["prior_ids_sha256"]:
        raise ValueError("Historical rollout journals differ from the study design")
    cohorts = {
        "fresh": load_eval_set(panels / "transfer.jsonl", set(design["fresh_cells"])),
        "feedback": load_eval_set(panels / "feedback.jsonl"),
    }
    all_new_ids = {
        name: {t.id for tasks in panel.values() for t in tasks} for name, panel in cohorts.items()
    }
    four_policies = set(SAVED.values())
    if not four_policies <= run_ids.keys():
        raise ValueError("Missing a saved policy's training journal")
    details, summaries = {}, {}
    for name, panel in cohorts.items():
        others = set().union(*(v for k, v in all_new_ids.items() if k != name))
        excluded = train_ids | old_ids | others
        groups = defaultdict(list)
        for cell, tasks in panel.items():
            for task in tasks:
                if task.id in excluded:
                    raise ValueError(f"Exact ID overlap for {name} puzzle {task.id}")
                orbit = equivalent_ids(task)
                matches = [run for run, ids in run_ids.items() if not orbit.isdisjoint(ids)]
                row = dict(
                    panel=name,
                    cell=cell,
                    structure=min(orbit),
                    historical_runs=matches,
                    four_saved_policies=bool(four_policies.intersection(matches)),
                    original_grid=not orbit.isdisjoint(old_ids),
                    other_panel=not orbit.isdisjoint(others),
                )
                details[task.id] = row
                groups[cell].append(row)
        groups["all"] = [row for group in groups.values() for row in group]
        summaries[name] = {
            cell: dict(
                puzzles=len(rows),
                structures=len({r["structure"] for r in rows}),
                historical=sum(bool(r["historical_runs"]) for r in rows),
                saved=sum(r["four_saved_policies"] for r in rows),
                parent=sum(design["ancestry"]["run"] in r["historical_runs"] for r in rows),
                original_grid=sum(r["original_grid"] for r in rows),
                other_panel=sum(r["other_panel"] for r in rows),
            )
            for cell, rows in groups.items()
        }
    extrap = load_eval_set(panels / "transfer.jsonl", set(design["extrap_cells"]))
    if train_domains.intersection(map(domain, extrap)):
        raise ValueError("An extrapolation cell shares a logical domain with historical training")
    train_four = set.union(*(run_ids[name] for name in four_policies))
    original = load_eval_set(old, set(design["fresh_cells"]))
    eligible = {
        "historical": {
            c: sorted(t.id for t in tasks if equivalent_ids(t).isdisjoint(train_four))
            for c, tasks in original.items()
        },
        "fresh": {
            c: sorted(t.id for t in tasks if not details[t.id]["four_saved_policies"])
            for c, tasks in cohorts["fresh"].items()
        },
    }
    grid = panel_ids(old)
    evaluated = {
        key: evaluation(history / "runs" / run / "eval/final", grid, 4, 16384)
        for key, run in SAVED.items()
    }
    return dict(
        panels=design["protected"],
        historical_journals=len(run_ids),
        historical_distinct_ids=len(train_ids),
        extrapolation_in_absent_domains=sum(map(len, extrap.values())),
        summary=summaries,
        puzzles=details,
        eligible=eligible,
        historical_sensitivity=sensitivity(evaluated, eligible["historical"]),
    )


def sensitivity_lines(result):
    lines = [
        f"{sum(result['puzzles_per_cell'].values())} puzzles across six held-out cells. "
        "Each cell has equal weight in accuracy and paired effects. Raw response totals "
        "weight individual responses equally.",
        "",
        "| Policy | Correct | Attempts | Equal-cell accuracy |",
        "|---|---:|---:|---:|",
    ]
    for key, row in result["policies"].items():
        lines.append(f"| {key} | {row['correct']} | {row['attempts']} | {row['accuracy']:.2%} |")
    lines += [
        "",
        "Paired differences in percentage points with 95% puzzle-bootstrap intervals.",
        "",
    ]
    for k, value in result["contrasts"].items():
        lines.append(f"- {k}, {ci(value)}")
    return lines


def score_saved(bundle, study, runs, out):
    audit_data = json.loads((study / "structure-overlap.json").read_text())
    path = study / "panels/transfer.jsonl"
    expected = audit_data["panels"]["transfer"]
    if sha(path) != expected:
        raise ValueError("Transfer panel differs from the structural audit")
    historical = json.loads((bundle / "report.json").read_text())["completed"]
    full_panel, evaluations = panel_ids(path), {}
    status = {"evaluations": {}}
    for key, original in SAVED.items():
        size = key.split("-")[0]
        run = runs / f"transfer28-saved-{size}"
        folder = run / original / "eval/transfer"
        ev = record(status, key, run, folder, full_panel, 24576, expected_hash=expected)
        if ev:
            meta, ref = status["evaluations"][key]["metadata"], historical[original]
            if any(meta[k] != ref[k] for k in ("model", "revision", "adapter_sha256")):
                raise ValueError(f"Saved policy differs from archived source for {original}")
            evaluations[key] = ev
    result = sensitivity(evaluations, audit_data["eligible"]["fresh"])
    result["transfer_sha256"] = expected
    result["audit_sha256"] = sha(study / "structure-overlap.json")
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Saved-adapter transfer on structurally unexposed puzzles",
        "",
        f"{len(evaluations)} of four policy evaluations have complete verified raw scores.",
        "",
        *sensitivity_lines(result),
    ]
    write_atomic(out / "results.md", "\n".join(lines) + "\n")
    write_atomic(out / "results.json", json.dumps(result, indent=2) + "\n")
    return result["complete"]


def render(data):
    lines = [
        "# Structural overlap in the frozen panels",
        "",
        "This audit uses puzzle definitions and historical training IDs. Two puzzles match "
        "if their alphabet size, code length and repetition rule agree and a global symbol "
        "renaming and position permutation make every scored clue identical. Clue order and "
        "generator overlap do not enter the puzzle ID. The script enumerates every relabeling "
        "and checks its original puzzle ID against the recorded training journals.",
        "",
        "| Panel | Cell | Puzzles | Distinct structures | In any historical training run | "
        "In the four saved policies' training | In the parent's training | In original "
        "evaluation grid | In the other new panel |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, cells in data["summary"].items():
        for cell, r in cells.items():
            lines.append(
                f"| {name} | {cell} | {r['puzzles']} | {r['structures']} | {r['historical']} "
                f"| {r['saved']} | {r['parent']} | {r['original_grid']} | {r['other_panel']} |"
            )
    lines += [
        "",
        f"The comparison covers {data['historical_distinct_ids']:,} distinct puzzle IDs "
        f"from {data['historical_journals']} training journals. All fresh and feedback puzzles "
        "have new exact IDs. The saved-policy column uses the union of the four high-learning-rate "
        "8B and 14B training runs. Counts refer to puzzles and can overlap across columns. "
        f"All {data['extrapolation_in_absent_domains']} extrapolation puzzles belong to logical "
        "domains absent from historical training. The study reuses that previously defined "
        "extrapolation panel. This audit describes the historical runs and preserves every "
        "puzzle in the frozen prospective endpoints.",
        "",
        "## Historical sensitivity at 16,384 tokens",
        "",
        "This exploratory comparison includes only original held-out puzzles whose structure "
        "was absent from all four saved policies' training histories.",
        "",
        *sensitivity_lines(data["historical_sensitivity"]),
        "",
        "For the same four saved policies, the fresh-panel analysis uses the corresponding "
        "common subset defined before a full fresh policy evaluation was available. "
        "The committed JSON fixes the included IDs. The independent-seed policies have their "
        "own training histories and are outside this diagnostic.",
        "",
        "The JSON records the equivalence class and matching training runs for each new puzzle. "
        "[Puzzle-level results](structure-overlap.json)",
        "",
        "```bash",
        "PYTHONPATH=src python scripts/v2_structure_overlap.py "
        "--bundle results/v2-completed-2026-11-28 --study results/v2-transfer-2026-11-28",
        "```",
        "",
        "To score saved-adapter rows, append `--saved-runs PATH_TO_RUNS --out OUTPUT_DIRECTORY` "
        "to the command. This also checks the adapter and base revision against the archive.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument(
        "--saved-runs", type=Path, help="score the frozen subset on the saved policies"
    )
    parser.add_argument("--out", type=Path, help="destination for the saved-policy sensitivity")
    args = parser.parse_args()
    if args.saved_runs or args.out:
        if not (args.saved_runs and args.out):
            parser.error("Use --saved-runs and --out together")
        complete = score_saved(args.bundle, args.study, args.saved_runs, args.out)
        print("complete" if complete else "pending")
        raise SystemExit(0 if complete else 2)
    with tempfile.TemporaryDirectory() as temp:
        verified_unpack(args.bundle, Path(temp))
        data = audit(args.study / "panels", Path(temp) / "v2")
    (args.study / "structure-overlap.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.study / "structure-overlap.md").write_text(render(data))
