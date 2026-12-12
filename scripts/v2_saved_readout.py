"""Capture or replay complete fresh-panel measurements before the longer extrapolation finishes."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from v2_closeout import ci
from v2_export import ROW_KEYS, jsonl_gz, read_gz_lines
from v2_rescore_texts import copy_checked
from v2_structure_overlap import SAVED, sensitivity
from v2_transfer_design import ROOT, sha
from v2_transfer_results import record, write_atomic

from acg_rl.v2.engine import summarize
from acg_rl.v2.evidence import KINDS, contrast, describe, panel_ids
from acg_rl.v2.protocol import outcome, score
from acg_rl.v2.space import load_eval_set

CAPS = (4096, 8192, 12288, 16384, 24576)
STUDY = ROOT / "results/v2-transfer-2026-11-28"
HISTORY = ROOT / "results/v2-completed-2026-11-28"


def capture(source, dest, panel, full_cells, tasks, prefix, saved, panel_hash):
    layout = source / "layout.json"
    if not layout.is_file():
        return False
    layout = json.loads(layout.read_text())
    names, size = layout["cells"], layout["chunk_cells"]
    if names != sorted(full_cells) or size <= 0:
        raise ValueError(f"Unexpected evaluation layout in {source}")
    needed = {}
    for i, cell in enumerate(names):
        if cell in panel:
            chunk = source / "chunks" / f"{i // size:03d}.jsonl.gz"
            needed.setdefault(chunk, set()).add(cell)
    if not all(p.is_file() for p in needed):
        return False
    meta = json.loads((source / "meta.json").read_text())
    if (
        any(meta[k] != saved[k] for k in ("model", "revision"))
        or meta.get("adapter_sha256") != saved["adapter_sha256"]
        or (meta["adapter"] is None) != (saved["adapter_sha256"] is None)
    ):
        raise ValueError(f"{source}: source policy differs from the original archive")
    rows = []
    for path, selected in needed.items():
        for r in read_gz_lines(path):
            if r["cell"] not in selected:
                continue
            checked = score(prefix + r["text"], tasks[r["task_id"]], finished=not r["capped"])
            if outcome(checked) != r["outcome"] or any(r[k] != v for k, v in checked.items()):
                raise ValueError(f"{path}: full response text disagrees with its recorded score")
            rows.append({k: r[k] for k in (*ROW_KEYS, "correct_at_cap", "outcome_at_cap")})
    roster = {(cell, task, i) for cell, ids in panel.items() for task in ids for i in range(4)}
    seen = {(r["cell"], r["task_id"], r["sample"]) for r in rows}
    if seen != roster or len(rows) != len(roster):
        raise ValueError(f"{source}: incomplete or duplicated panel responses")
    meta["source_chunks_sha256"] = {p.name: sha(p) for p in needed}
    meta["terminal_texts_checked"] = len(rows)
    meta["selected_cells"] = sorted(panel)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "panel"
        stage.mkdir()
        (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        (stage / "summary.json").write_text(json.dumps(summarize(rows, CAPS[:-1]), indent=2) + "\n")
        (stage / "rows.jsonl.gz").write_bytes(jsonl_gz(rows))
        record(
            {"evaluations": {}}, dest.name, source, stage, panel, CAPS[-1], expected_hash=panel_hash
        )
        if dest.exists():
            if any(sha(p) != sha(dest / p.name) for p in stage.iterdir()):
                raise ValueError(f"Captured evidence differs from the existing result in {dest}")
        else:
            stage.rename(dest)
    return True


def panel_sources(study, history):
    design = json.loads((study / "panels/design.json").read_text())
    transfer = study / "panels/transfer.jsonl"
    digest = design["protected"]["transfer"]
    if sha(transfer) != digest:
        raise ValueError("Frozen transfer panel has changed")
    full = panel_ids(transfer)
    archive = json.loads((history / "report.json").read_text())["completed"]
    templates = json.loads((history / "text-rescore.json").read_text())["templates"]
    return design, transfer, digest, full, archive, templates


def capture_full(study, history, runs, out):
    """Build a compact transfer run tree that the standard reporter can replay offline."""
    _, transfer, digest, panel, archive, templates = panel_sources(study, history)
    tasks = {t.id: t for group in load_eval_set(transfer).values() for t in group}
    verified = 0
    for size in ("8b", "14b"):
        job = f"transfer28-saved-{size}"
        provenance = Path(job) / "code/GIT.txt"
        if (runs / provenance).is_file():
            copy_checked(runs / provenance, out / provenance)
        for arm in ("uniform", "joint_lr", "base"):
            owner = "base" if arm == "base" else SAVED[f"{size}-{arm}"]
            reference = archive[SAVED[f"{size}-uniform"]]
            saved = dict(reference, adapter_sha256=None) if arm == "base" else archive[owner]
            template = templates[saved["model"]]
            if template["revision"] != saved["revision"]:
                raise ValueError(f"Unexpected tokenizer revision for {job}/{owner}")
            rel = Path(job) / owner / "eval/transfer"
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            verified += capture(
                runs / rel, dest, panel, panel, tasks, template["assistant_prefix"], saved, digest
            )
    return verified


def readout(study, history, out, runs=None):
    design, transfer, digest, full, archive, templates = panel_sources(study, history)
    fresh = {c: full[c] for c in design["fresh_cells"]}
    frozen_tasks = load_eval_set(transfer, set(fresh))
    tasks = {t.id: t for group in frozen_tasks.values() for t in group}
    audited = json.loads((study / "structure-overlap.json").read_text())
    if audited["panels"]["transfer"] != digest:
        raise ValueError("The structural subset is bound to a different panel")
    out.mkdir(parents=True, exist_ok=True)
    result = dict(transfer_sha256=digest, policies={}, contrasts={})
    evaluated = {}
    for key, original in SAVED.items():
        saved = archive[original]
        dest = out / original
        if runs:
            source = runs / f"transfer28-saved-{key.split('-')[0]}" / original / "eval/transfer"
            capture(
                source,
                dest,
                fresh,
                full,
                tasks,
                templates[saved["model"]]["assistant_prefix"],
                saved,
                digest,
            )
        if not dest.exists():
            continue
        status = {"evaluations": {}}
        ev = record(status, key, dest, dest, fresh, CAPS[-1], expected_hash=digest)
        if ev is None:
            raise ValueError(f"Missing summary for {key}")
        meta = status["evaluations"][key]["metadata"]
        if any(meta[k] != saved[k] for k in ("model", "revision", "adapter_sha256")):
            raise ValueError(f"{key}: policy identity differs from the original archive")
        if meta["selected_cells"] != sorted(fresh) or meta["terminal_texts_checked"] != ev["rows"]:
            raise ValueError(f"{key}: fresh-panel provenance mismatch")
        capped = Counter()
        extra_tokens = 0
        for r in read_gz_lines(dest / "rows.jsonl.gz"):
            if r["outcome_at_cap"]["16384"] == "capped":
                capped[r["outcome"]] += 1
            extra_tokens += max(0, r["n_tokens"] - 16384)
        scores = {str(c): describe(ev, sorted(fresh), c) for c in CAPS}
        if sum(capped.values()) != scores["16384"]["outcomes"]["capped"]:
            raise ValueError(f"{key}: mismatch in length-limited responses")
        result["policies"][key] = dict(
            scores=scores,
            capped_at_16384_then={k: capped[k] for k in KINDS},
            extra_tokens_after_16384=extra_tokens,
            accuracy_change_16k_to_24k=contrast([(1, ev)], fresh, 24576, baseline_cap=16384),
            rows_sha256=sha(dest / "rows.jsonl.gz"),
        )
        evaluated[key] = ev
    terms = {}
    for size in ("8b", "14b"):
        joint, uniform = f"{size}-joint_lr", f"{size}-uniform"
        if joint in evaluated and uniform in evaluated:
            terms[size] = [(1, evaluated[joint]), (-1, evaluated[uniform])]
    if len(terms) == 2:
        terms["14b minus 8b"] = terms["14b"] + [(-w, ev) for w, ev in terms["8b"]]
    result["contrasts"] = {
        k: {str(c): contrast(pair, sorted(fresh), c) for c in CAPS} for k, pair in terms.items()
    }
    result["contrast_change_16k_to_24k"] = {
        k: contrast(pair, fresh, 24576, baseline_cap=16384) for k, pair in terms.items()
    }
    structures = {i: audited["puzzles"][i]["structure"] for ids in fresh.values() for i in ids}
    result["structure_cluster_bootstrap"] = dict(
        distinct=len(set(structures.values())),
        per_cell={c: len({structures[i] for i in ids}) for c, ids in fresh.items()},
        contrasts={
            k: contrast(pair, fresh, 16384, clusters=structures) for k, pair in terms.items()
        },
    )
    result["structurally_unexposed"] = sensitivity(evaluated, audited["eligible"]["fresh"])
    result["complete"] = set(evaluated) == set(SAVED)
    return result


def markdown(result):
    policies = result["policies"]
    lines = [
        "# Transfer of the saved policies to 144 fresh puzzles",
        "",
        f"Complete measurements are available for {len(policies)}/4 policies. Each has all 576 "
        "responses across six held-out cells. "
        "Every terminal answer was rescored from the original text. Shorter budgets use the "
        "actual token prefixes of the 24,576-token generations.",
        "",
        "| Policy | Correct at 8,192 | At 12,288 | At 16,384 | At 24,576 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in SAVED:
        scores = policies[key]["scores"] if key in policies else {}
        counts = [str(scores[str(c)]["correct"]) if scores else "—" for c in CAPS[1:]]
        lines.append(f"| {key} | " + " | ".join(counts) + " |")
    if result["contrasts"]:
        lines += [
            "",
            "Paired differences in percentage points with 95% puzzle-bootstrap intervals.",
            "",
        ]
        for k, v in result["contrasts"].items():
            lines.append(
                f"- {k} at 16,384 tokens {ci(v['16384'])} and at 24,576 tokens {ci(v['24576'])}."
            )
    groups = result["structure_cluster_bootstrap"]
    lines += [
        "",
        f"The 144 puzzles span {groups['distinct']} distinct structures under symbol and position "
        "relabeling. A supplementary 16,384-token interval resamples whole structures within each "
        "cell, keeping all member puzzles together and preserving the accuracy estimand.",
    ]
    if groups["contrasts"]:
        lines.append("")
        for k, value in groups["contrasts"].items():
            lines.append(f"- {k}, {ci(value)} with structure resampling.")
    lines += [
        "",
        "## What happened to the responses capped at 16,384 tokens?",
        "",
        "| Policy | Capped at 16,384 | Correct at 24,576 | Wrong | Still capped | Invalid "
        "| Total extra tokens | Accuracy gain, points [95% interval] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in policies.items():
        ends = row["capped_at_16384_then"]
        lines.append(
            f"| {key} | {sum(ends.values())} | "
            + " | ".join(str(ends[k]) for k in KINDS)
            + f" | {row['extra_tokens_after_16384']:,} | {ci(row['accuracy_change_16k_to_24k'])} |"
        )
    lines += [
        "",
        "Extra tokens and accuracy gains use all responses. The paired budget-change and "
        "structure-resampling analyses were added after the first uniform result and before "
        "either within-size effect was available.",
    ]
    if result["contrast_change_16k_to_24k"]:
        lines.append("")
    for k, value in result["contrast_change_16k_to_24k"].items():
        lines.append(f"- Change in the {k} contrast from 16,384 to 24,576 tokens, {ci(value)}.")
    lines += [
        "",
        "The JSON includes the common 109-puzzle structural sensitivity and the counts for each "
        "cell. Each policy directory contains the scored rows, model and adapter identity, and "
        "source chunk hashes. The independent-seed training runs are reported separately. "
        "[Numerical results](results.json) · [Study protocol](../README.md)",
        "",
        "Replay this table with `PYTHONPATH=src python scripts/v2_saved_readout.py` from the "
        "repository root. On Bouchet, pass `--runs PATH_TO_RUNS` to capture completed policies.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--runs", type=Path, help="capture completed cells from the full raw runs")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--full-transfer",
        action="store_true",
        help="rescore both panels, including the base models",
    )
    parser.add_argument(
        "--require-complete", action="store_true", help="exit with status 2 for an incomplete panel"
    )
    args = parser.parse_args()
    if args.full_transfer:
        if not (args.runs and args.out):
            parser.error("--full-transfer requires --runs and --out")
        count = capture_full(args.study, args.history, args.runs, args.out)
        print(f"{count}/6 complete full transfer evaluations")
        raise SystemExit(2 if args.require_complete and count != 6 else 0)
    out = args.out or args.study / "fresh-saved"
    result = readout(args.study, args.history, out, args.runs)
    write_atomic(out / "results.json", json.dumps(result, indent=2) + "\n")
    write_atomic(out / "README.md", markdown(result))
    print(f"{len(result['policies'])}/{len(SAVED)} complete fresh panels")
    if args.require_complete and not result["complete"]:
        raise SystemExit(2)
