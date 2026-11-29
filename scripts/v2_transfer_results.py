"""Score frozen transfer endpoints and randomized checkpoint interventions as runs finish."""

import argparse
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

from v2_export import ROW_KEYS, jsonl_gz, read_gz_lines, write_archive
from v2_transfer_design import PANELS, ROOT, SCRATCH, sha

from acg_rl.v2.evidence import contrast, cost, describe, evaluation, panel_ids

PREFIX = "transfer28-"


def record(output, key, run, folder, panel, full_cap, *, cfg_fields=None, expected_hash=None):
    status = {"directory": str(folder), "job_name": "acg2-" + run.name, "status": "pending"}
    output["evaluations"][key] = status
    if cfg_fields:
        cfg_path = run / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            if any(cfg[k] != value for k, value in cfg_fields.items()):
                raise ValueError(f"{run}: configuration does not match design")
        if not (run / "DONE").exists():
            return None
        if not cfg_path.exists():
            raise ValueError(f"{run}: missing training configuration")
        if cfg["panel_hashes"].get(cfg["final_set"]) != expected_hash or (
            cfg["final_eval_samples"],
            cfg["final_eval_cap"],
            cfg["eval_temperature"],
            cfg["eval_top_p"],
            cfg["eval_top_k"],
            cfg["eval_presence_penalty"],
        ) != (4, full_cap, 0.6, 0.95, 20, 0.0):
            raise ValueError(f"{run}: mismatched final decoding or frozen inputs")
        status["training"] = cost(run, cfg)
        state = json.loads((run / "DONE").read_text())
        status["feedback_milestones"] = {
            k: v for k, v in state["evals"].items() if k.startswith("tokens_")
        }
    if not (folder / "summary.json").exists():
        if cfg_fields:
            raise ValueError(f"{run}: DONE without its final evaluation")
        return None
    if expected_hash and not cfg_fields:
        meta = json.loads((folder / "meta.json").read_text())
        if (
            meta["eval_sha256"] != expected_hash
            or meta["samples"] != 4
            or meta["max_tokens"] != full_cap
            or meta["eval_seed"] != 144
            or (meta["temperature"], meta["top_p"], meta["top_k"], meta["presence_penalty"])
            != (0.6, 0.95, 20, 0.0)
        ):
            raise ValueError(f"{folder}: mismatched decoding or panel")
        status["metadata"] = meta
    ev = evaluation(folder, panel, 4, full_cap)
    status.update(status="complete", rows=ev["rows"], completion_tokens=sum(ev["lengths"].values()))
    return ev


def record_replication(out, key, run, test, design, size, arm):
    return record(
        out,
        key,
        run,
        run / "eval/final",
        test,
        16384,
        cfg_fields=dict(
            arm=arm,
            model=f"Qwen/Qwen3-{size.upper()}",
            lr=5e-5,
            seed=design["replication_seed"],
            token_budget=100_000_000,
        ),
        expected_hash=design["protected"]["transfer"],
    )


def scores_by_panel(ev, subsets):
    return {
        name: {str(c): describe(ev, cells, c) for c in ev["caps"]}
        for name, cells in subsets.items()
    }


def paired_panels(terms, subsets):
    return {
        name: {str(cap): contrast(terms, cells, cap) for cap in terms[0][1]["caps"]}
        for name, cells in subsets.items()
    }


def report(panels, runs, *, direct=False, saved_only=False):
    if direct and saved_only:
        raise ValueError("Choose one study")
    design = json.loads((panels / "design.json").read_text())
    for name, digest in design["protected"].items():
        if sha(panels / f"{name}.jsonl") != digest:
            raise ValueError("Frozen panel content changed")
    test, feedback = [panel_ids(panels / f"{name}.jsonl") for name in ("transfer", "feedback")]
    subsets = {"fresh": design["fresh_cells"], "extrapolation": design["extrap_cells"]}
    out = {"evaluations": {}, "contrasts": {}, "interventions": {}, "block_contrasts": {}}
    if direct:
        policies = {}
        for arm in ("mixed_lr", "joint_lr", "uniform"):
            key = "direct-8b" if arm == "mixed_lr" else f"rep-8b-{arm}"
            ev = record_replication(out, key, runs / (PREFIX + key), test, design, "8b", arm)
            if ev:
                policies[arm] = ev
                out["evaluations"][key]["panels"] = scores_by_panel(ev, subsets)
        for reference in ("joint_lr", "uniform"):
            if "mixed_lr" in policies and reference in policies:
                terms = [(1, policies["mixed_lr"]), (-1, policies[reference])]
                out["contrasts"][f"mixed_lr minus {reference}"] = paired_panels(terms, subsets)
        out["complete"] = len(policies) == 3
        out["study"] = "mixed-group follow-up"
        return out
    for phase in ("saved",) if saved_only else ("saved", "rep"):
        policies = {}
        cap = 24576 if phase == "saved" else 16384
        for size in ("8b", "14b"):
            prefix = PREFIX + f"{phase}-{size}"
            arms = ("uniform", "joint_lr", "base") if phase == "saved" else ("uniform", "joint_lr")
            for arm in arms:
                key = f"{phase}-{size}-{arm}"
                if phase == "saved":
                    run = runs / prefix
                    model = "base" if arm == "base" else f"v2-{size}-lr5e5-{arm}"
                    ev = record(
                        out,
                        key,
                        run,
                        run / model / "eval/transfer",
                        test,
                        cap,
                        expected_hash=design["protected"]["transfer"],
                    )
                else:
                    run = runs / f"{prefix}-{arm}"
                    ev = record_replication(out, key, run, test, design, size, arm)
                if ev:
                    policies[size, arm] = ev
                    out["evaluations"][key]["panels"] = scores_by_panel(ev, subsets)
            if (size, "uniform") in policies and (size, "joint_lr") in policies:
                terms = [(1, policies[size, "joint_lr"]), (-1, policies[size, "uniform"])]
                out["contrasts"][f"{phase}-{size}"] = paired_panels(terms, subsets)
            if (size, "base") in policies:
                for arm in ("uniform", "joint_lr"):
                    if (size, arm) in policies:
                        terms = [(1, policies[size, arm]), (-1, policies[size, "base"])]
                        key = f"{phase}-{size}-{arm} minus base"
                        out["contrasts"][key] = paired_panels(terms, subsets)
        if all((s, a) in policies for s in ("8b", "14b") for a in ("uniform", "joint_lr")):
            terms = [
                (1, policies["14b", "joint_lr"]),
                (-1, policies["14b", "uniform"]),
                (-1, policies["8b", "joint_lr"]),
                (1, policies["8b", "uniform"]),
            ]
            out["contrasts"][f"{phase}-interaction"] = paired_panels(terms, subsets)
    if saved_only:
        out["complete"] = all(v["status"] == "complete" for v in out["evaluations"].values())
        out["study"] = "saved-policy transfer"
        return out
    parent_run = runs / (PREFIX + "parent")
    parent = record(
        out,
        "parent",
        parent_run,
        parent_run / design["ancestry"]["run"] / "eval/feedback",
        feedback,
        16384,
        expected_hash=design["protected"]["feedback"],
    )
    if parent:
        if (
            out["evaluations"]["parent"]["metadata"]["adapter_sha256"]
            != design["ancestry"]["checkpoint"]
        ):
            raise ValueError("Parent baseline and fork do not share weights")
        out["evaluations"]["parent"]["feedback"] = describe(parent, sorted(feedback), 16384)
    blocks = {}
    for seed, stratum in design["block_order"]:
        key = f"block-{seed}-{stratum}"
        run = runs / (PREFIX + key)
        ev = record(
            out,
            key,
            run,
            run / "eval/final",
            feedback,
            16384,
            cfg_fields=dict(
                seed=seed,
                arm="uniform",
                train_cells=design["strata"][stratum],
                token_budget=design["block_budget"],
                finish_group=True,
            ),
            expected_hash=design["protected"]["feedback"],
        )
        if ev:
            out["evaluations"][key]["feedback"] = describe(ev, sorted(feedback), 16384)
        if ev and parent:
            tokens = out["evaluations"][key]["training"]["tokens"]
            if not design["block_budget"] <= tokens < design["block_budget"] + 8 * 12288:
                raise ValueError(f"{run}: block budget exceeded by more than one group")
            terms = [(1e6 / tokens, ev), (-1e6 / tokens, parent)]
            blocks[seed, stratum] = terms
            out["interventions"][key] = contrast(terms, sorted(feedback), 16384)
    for seed in sorted({s for s, _ in design["block_order"]}):
        if all((seed, s) in blocks for s in design["strata"]):
            terms = [
                (weight * coef, ev)
                for s, weight in (("frontier", 1), ("easy", -0.5), ("hard", -0.5))
                for coef, ev in blocks[seed, s]
            ]
            out["block_contrasts"][str(seed)] = contrast(terms, sorted(feedback), 16384)
    out["complete"] = all(v["status"] == "complete" for v in out["evaluations"].values())
    return out


def display_ci(x):
    return f"{100 * x['estimate']:+.2f} [{100 * x['lo']:+.2f}, {100 * x['hi']:+.2f}]"


def markdown(data):
    n = sum(item["status"] == "complete" for item in data["evaluations"].values())
    lines = [
        "# Saved policies and their base models"
        if data.get("study") == "saved-policy transfer"
        else "# Transfer study results",
        "",
        f"{n} of {len(data['evaluations'])} planned policy evaluations have complete raw rows.",
        "",
        "| Policy | Panel | Correct at 16k | Attempts | Generated tokens, full panel |",
        "|---|---|---:|---:|---:|",
    ]
    for key, item in data["evaluations"].items():
        if item["status"] != "complete":
            lines.append(f"| {key} | {item['status']} | — | — | — |")
            continue
        for panel, values in item.get("panels", {}).items():
            result = values["16384"]
            lines.append(
                f"| {key} | {panel} | {result['correct']} | {result['attempts']} "
                f"| {item['completion_tokens']:,} |"
            )
        if "feedback" in item:
            result = item["feedback"]
            lines.append(
                f"| {key} | feedback | {result['correct']} | {result['attempts']} "
                f"| {item['completion_tokens']:,} |"
            )
    lines += [
        "",
        "## Paired effects",
        "",
        "Differences are percentage points at 16,384 tokens. The 95% intervals resample "
        "paired puzzles within cells and condition on the trained policies.",
        "",
    ]
    for key, panels in data["contrasts"].items():
        for name, values in panels.items():
            lines.append(f"- {key}, {name} {display_ci(values['16384'])}")
    if data.get("study") in ("mixed-group follow-up", "saved-policy transfer"):
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "## Checkpoint interventions",
        "",
        "Change in feedback accuracy in percentage points per million sampled training tokens. "
        "Each block contrast compares frontier training with the mean of easy and hard training.",
        "",
    ]
    for key, value in data["interventions"].items():
        lines.append(f"- {key} {display_ci(value)}")
    for key, value in data["block_contrasts"].items():
        lines.append(f"- Block {key}, frontier advantage {display_ci(value)}")
    return "\n".join(lines) + "\n"


def write_atomic(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def add_accounting(data, path):
    if not path.exists():
        return
    with path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="|"))
    data["scheduler"] = rows
    for item in data["evaluations"].values():
        attempts = [r for r in rows if r["JobName"] == item["job_name"]]
        if not attempts or item["status"] == "complete":
            continue
        state = attempts[-1]["State"].split()[0].rstrip("+")
        item["status"] = "completed job missing evidence" if state == "COMPLETED" else state.lower()
        item["exit_code"] = attempts[-1]["ExitCode"]


def archive_evidence(out, panels, runs, data):
    files = {f"study/panels/{p.name}": p.read_bytes() for p in sorted(panels.glob("*"))}
    for name in ("results.md", "results.json", "accounting.tsv"):
        if (out / name).exists():
            files[f"study/{name}"] = (out / name).read_bytes()
    for item in data["evaluations"].values():
        if item["status"] != "complete":
            continue
        path = Path(item["directory"])
        rel = path.relative_to(runs)
        base = runs / rel.parts[0]

        def keep(p):
            if p.is_file():
                files[f"study/runs/{p.relative_to(runs)}"] = p.read_bytes()

        for name in ("DONE", "config.json", "train_log.jsonl", "code/GIT.txt"):
            keep(base / name)
        for p in base.glob("slurm-*.out"):
            keep(p)
        for p in base.glob("eval/tokens_*/summary.json"):
            keep(p)
            compact = p.parent / "rows.jsonl.gz"
            if compact.is_file():
                keep(compact)
            else:
                fields = (*ROW_KEYS, "correct_at_cap", "outcome_at_cap")
                files[f"study/runs/{compact.relative_to(runs)}"] = jsonl_gz(
                    {k: r[k] for k in fields}
                    for c in sorted((p.parent / "chunks").glob("*.jsonl.gz"))
                    for r in read_gz_lines(c)
                )
        rollouts = base / "rollouts.jsonl.gz"
        if rollouts.exists():
            fields = ("step", "cell", "task_id", "sample", "reward", "outcome", "n_tokens")
            files[f"study/runs/{base.name}/rollout_outcomes.jsonl.gz"] = jsonl_gz(
                {k: row[k] for k in fields} for row in read_gz_lines(rollouts)
            )
        else:
            keep(base / "rollout_outcomes.jsonl.gz")
        for name in ("summary.json", "meta.json", "layout.json"):
            keep(path / name)
        if (path / "rows.jsonl.gz").exists():
            keep(path / "rows.jsonl.gz")
        else:
            rows = (
                {k: r[k] for k in (*ROW_KEYS, "correct_at_cap", "outcome_at_cap")}
                for chunk in sorted((path / "chunks").glob("*.jsonl.gz"))
                for r in read_gz_lines(chunk)
            )
            files[f"study/runs/{rel}/rows.jsonl.gz"] = jsonl_gz(rows)
    if (ROOT / "GIT.txt").exists():
        revision = (ROOT / "GIT.txt").read_text().splitlines()[0].split()[1]
    else:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    write_archive(out, files, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=SCRATCH / "runs")
    parser.add_argument("--panels", type=Path, default=PANELS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--archive", action="store_true", help="pack replayable compact evidence")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--direct", action="store_true", help="report the 8B mixed-group follow-up")
    mode.add_argument("--saved-only", action="store_true", help="report saved adapters and bases")
    args = parser.parse_args()
    data = report(args.panels, args.runs, direct=args.direct, saved_only=args.saved_only)
    args.out.mkdir(parents=True, exist_ok=True)
    add_accounting(data, args.out / "accounting.tsv")
    write_atomic(args.out / "results.json", json.dumps(data, indent=2) + "\n")
    write_atomic(args.out / "results.md", markdown(data))
    if args.archive:
        archive_evidence(args.out, args.panels, args.runs, data)
    n = sum(r["status"] == "complete" for r in data["evaluations"].values())
    print(f"{n}/{len(data['evaluations'])} complete")
    if args.require_complete and not data["complete"]:
        raise SystemExit(2)
