"""Rebuild the full seed-0 comparison from the checksummed compact historical archive."""

import argparse
import gzip
import hashlib
import json
import math
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

from acg_rl.v2.evidence import contrast, cost, describe, evaluation, panel_ids

HOLDOUT_CAP = 16384


def verified_unpack(folder, target):
    inventory = json.loads((folder / "inventory.json").read_text())
    archive = folder / inventory["archive"]
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != inventory["archive_sha256"]:
            raise ValueError("Archive checksum mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        seen = set()
        for member in tar:
            dest = target / member.name
            if (
                not member.isfile()
                or member.name in seen
                or not dest.resolve().is_relative_to(target.resolve())
            ):
                raise ValueError(f"Unexpected archive member {member.name}")
            with tar.extractfile(member) as source:
                data = source.read()
            expected = inventory["files"][member.name]
            if (
                len(data) != expected["bytes"]
                or hashlib.sha256(data).hexdigest() != expected["sha256"]
            ):
                raise ValueError(f"Member checksum mismatch: {member.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            seen.add(member.name)
        if seen != set(inventory["files"]):
            raise ValueError("Archive inventory incomplete")


def aggregate(root):
    grid, extrap = [
        panel_ids(root / "space" / f"{name}.jsonl") for name in ("eval_v1", "extrap_v1")
    ]
    complete, incomplete, bases, grouped = {}, {}, {}, defaultdict(dict)
    protected = set().union(*grid.values(), *extrap.values())
    all_train_ids, checked_journals = set(), {}
    for run in sorted((root / "runs").iterdir()):
        if run.name.startswith("screen-"):
            bases[run.name] = {}
            for label, panel in (("eval", grid), ("extrap", extrap)):
                folder = run / label
                if not (folder / "summary.json").exists():
                    bases[run.name][label] = {"status": "incomplete or absent"}
                    continue
                cells = json.loads((folder / "summary.json").read_text())["cells"]
                selected = {k: panel[k] for k in cells}
                meta = (
                    json.loads((folder / "meta.json").read_text())
                    if (folder / "meta.json").exists()
                    else {}
                )
                samples = meta.get(
                    "samples", next(iter(cells.values()))["n"] // len(next(iter(selected.values())))
                )
                ev = evaluation(folder, selected, samples, meta.get("max_tokens", HOLDOUT_CAP))
                bases[run.name][label] = {
                    "status": "complete",
                    "cells": sorted(selected),
                    "rows": ev["rows"],
                    "at_full_cap": describe(ev, sorted(selected), ev["caps"][-1]),
                }
            continue
        if not run.name.startswith("v2-"):
            continue
        journal = run / "rollout_outcomes.jsonl.gz"
        if journal.exists():
            cfg = json.loads((run / "config.json").read_text())
            allowed = set(cfg["train_cells"])
            unique, count = set(), 0
            with gzip.open(journal, "rt") as stream:
                for line in stream:
                    row = json.loads(line)
                    task = row["task_id"]
                    if task in protected or row["cell"] not in allowed:
                        raise ValueError(f"{run}: protected puzzle or cell in the rollout journal")
                    unique.add(task)
                    count += 1
            all_train_ids.update(unique)
            checked_journals[run.name] = {"rows": count, "distinct_ids": len(unique)}
        if not (run / "DONE").exists():
            log = run / "train_log.jsonl"
            last = (
                json.loads(log.read_text().splitlines()[-1])
                if log.exists() and log.stat().st_size
                else {}
            )
            incomplete[run.name] = {"steps": last.get("step", 0), "tokens": last.get("tokens", 0)}
            continue
        # The early Qwen3 trainer hard-coded these values before exposing CLI flags.
        cfg = dict(mask_truncated=False, eval_temperature=0.6, eval_top_p=0.95, eval_top_k=20)
        cfg.update(json.loads((run / "config.json").read_text()))
        ev = evaluation(run / "eval/final", grid, cfg["final_eval_samples"], cfg["final_eval_cap"])
        cells = sorted(cfg["ood_cells"])
        if set(cfg["train_cells"]) != set(grid) - set(cells):
            raise ValueError(f"{run}: training and held-out cells do not partition the grid")
        keyfields = (
            "model",
            "revision",
            "lr",
            "seed",
            "token_budget",
            "cap",
            "group",
            "prompts_per_step",
            "lora_r",
            "lora_alpha",
            "train_temperature",
            "adv_scale",
            "sel_exploration",
            "sel_temperature",
            "sel_decay",
            "mask_truncated",
            "eval_temperature",
            "eval_top_k",
            "eval_top_p",
            "final_eval_samples",
            "final_eval_cap",
        )
        if (
            cfg["arm"] in {"uniform", "joint_lr"}
            and not cfg["mask_truncated"]
            and cfg["sel_exploration"] == 0.1
        ):
            group = grouped[
                tuple(cfg[k] for k in keyfields)
                + (cfg.get("eval_presence_penalty", 0.0), tuple(cells))
            ]
            if cfg["arm"] in group:
                raise ValueError(f"Multiple indistinguishable paired runs: {run}")
            group[cfg["arm"]] = (run.name, ev)
        result = dict(
            model=cfg["model"],
            revision=cfg["revision"],
            arm=cfg["arm"],
            seed=cfg["seed"],
            lr=cfg["lr"],
            heldout=cells,
            cost=cost(run, cfg),
            checked_final_rows=ev["rows"],
            scores={str(c): describe(ev, cells, c) for c in ev["caps"]},
            adapter_sha256=(run / "final_adapter.sha256").read_text().strip(),
        )
        if (run / "eval/extrap/summary.json").exists():
            ext = evaluation(run / "eval/extrap", extrap, cfg["final_eval_samples"], HOLDOUT_CAP)
            result["extrapolation"] = describe(ext, sorted(extrap), HOLDOUT_CAP)
        complete[run.name] = result
    # Some submitted arms never wrote any files, so the compact archive has no run directory.
    for line in (root / "jobs.tsv").read_text().splitlines():
        name = line.split("\t")[2]
        if name.startswith("v2-") and name not in complete:
            incomplete.setdefault(name, {"steps": 0, "tokens": 0})
    pairs, cross_size = [], {}
    for group in grouped.values():
        if set(group) == {"uniform", "joint_lr"}:
            un, u = group["uniform"]
            jn, j = group["joint_lr"]
            row = complete[un]
            if row["lr"] == 5e-5 and row["model"] in {"Qwen/Qwen3-8B", "Qwen/Qwen3-14B"}:
                cross_size[row["model"]] = (j, u, row["heldout"])
            pairs.append(
                dict(
                    model=row["model"],
                    lr=row["lr"],
                    seed=row["seed"],
                    uniform=un,
                    joint=jn,
                    contrasts={
                        str(c): contrast([(1, j), (-1, u)], row["heldout"], c) for c in u["caps"]
                    },
                )
            )
    interaction, failure_contributions = {}, {}
    if len(cross_size) == 2:
        j14, u14, cells = cross_size["Qwen/Qwen3-14B"]
        j8, u8, other_cells = cross_size["Qwen/Qwen3-8B"]
        if cells != other_cells:
            raise ValueError("Different cross-size panel")
        terms = [(1, j14), (-1, u14), (-1, j8), (1, u8)]
        interaction = {str(c): contrast(terms, cells, c) for c in j14["caps"]}
        # Correctness is the complement of the three mutually exclusive failure outcomes.
        fewer_failures = [(-weight, ev) for weight, ev in terms]
        failure_contributions = {
            kind: contrast(fewer_failures, cells, HOLDOUT_CAP, terminal_outcome=kind)
            for kind in ("capped", "wrong", "invalid")
        }
        if not math.isclose(
            sum(v["estimate"] for v in failure_contributions.values()),
            interaction[str(HOLDOUT_CAP)]["estimate"],
            abs_tol=1e-12,
        ):
            raise ValueError("Terminal outcomes do not partition the model-size interaction")
    return dict(
        completed=complete,
        incomplete=incomplete,
        base_screens=bases,
        matched_pairs=pairs,
        exploratory_interaction=interaction,
        exploratory_failure_contributions=failure_contributions,
        training_overlap_audit={
            "protected_ids": len(protected),
            "distinct_training_ids": len(all_train_ids),
            "distinct_ids_sha256": hashlib.sha256(
                "\n".join(sorted(all_train_ids)).encode()
            ).hexdigest(),
            "overlap": 0,
            "journals": checked_journals,
        },
    )


def ci(x):
    return f"{100 * x['estimate']:+.2f} [{100 * x['lo']:+.2f}, {100 * x['hi']:+.2f}]"


def render(report, text_check=None):
    runs, pairs = report["completed"], report["matched_pairs"]
    responses = sum(r["checked_final_rows"] for r in runs.values())
    other = report["incomplete"]
    partially_trained = sum(r["steps"] > 0 for r in other.values())
    audit = report["training_overlap_audit"]
    raw_note = []
    if text_check is not None:
        if text_check["terminal_responses"] != responses:
            raise ValueError("Full-text audit covers a different number of final responses")
        raw_note = [
            f"An additional audit rescored all {responses:,} final answers from their original "
            "completion text, model chat templates and recorded generation-stop flags. "
            f"It found {text_check['terminal_mismatches']} terminal scoring discrepancies. "
            "The full response chunks, training journals and loadable adapters are preserved "
            "on Bouchet under `runs/v2-completed-2026-11-28/raw/`. "
            "[Text-rescoring record](text-rescore.json)",
            "",
        ]
    lines = [
        "# Completed November seed-0 runs",
        "",
        f"Verified {len(runs)} completed training runs and {responses:,} final response records "
        "against the frozen puzzle IDs and saved summaries. The historical archive includes "
        "base screens, training ledgers, compact rollout and evaluation rows, model configs, "
        "adapter identities, source hashes and scheduler records.",
        "",
        *raw_note,
        f"The ledger also contains {partially_trained} partially trained runs and "
        f"{len(other) - partially_trained} submitted arms with no recorded training steps.",
        "",
        f"The {len(audit['journals'])} available rollout journals contain "
        f"{audit['distinct_training_ids']:,} distinct training puzzle IDs. "
        f"All were disjoint from the {audit['protected_ids']:,} original evaluation and "
        "extrapolation puzzles. Every logged training cell belonged to its run's allowed split.",
        "",
        "The six held-out cells contain 24 puzzles each and four responses per puzzle. The "
        "intervals below resample paired puzzles within their original cells. They describe "
        "evaluation uncertainty conditional on this training seed. Device types and code "
        "versions can differ among historical runs.",
        "",
        "| Model | Optimizer LR | Uniform correct / 576 | Adaptive correct / 576 | Adaptive "
        "minus uniform, points [95% interval] |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in pairs:
        u, j = (runs[p[k]]["scores"]["16384"]["correct"] for k in ("uniform", "joint"))
        lines.append(
            f"| {p['model'].split('/')[-1]} | {p['lr']:g} | {u} | {j} | "
            f"{ci(p['contrasts']['16384'])} |"
        )
    lines += [
        "",
        "The exploratory 14B minus 8B difference in the adaptive effect was "
        + ci(report["exploratory_interaction"]["8192"])
        + " points at 8,192 tokens and "
        + ci(report["exploratory_interaction"]["16384"])
        + " at 16,384 tokens. "
        "The same puzzle resample is used across all four arms.",
        "",
        "![At every scored answer budget, adaptive training raises held-out accuracy at 14B "
        "and lowers it at 8B. The gap is widest at 8,192 tokens.](budget-effects.png)",
        "",
        "Each point compares joint logistic selection with uniform sampling at the same "
        "optimizer learning rate (5e-5) and training seed (0). Bars show pointwise 95% "
        "percentile intervals from 4,000 paired bootstrap draws across the 144 puzzles, "
        "stratified by held-out cell. Each puzzle has four responses per policy. "
        "[Vector figure](budget-effects.pdf) · [Numerical estimates and intervals](report.json)",
        "",
        "### Which outcomes account for the size difference?",
        "",
        "At the full 16,384-token cap, each sampled response has one terminal outcome. "
        "The table covers the four policies in the size comparison, with 576 attempts per row.",
        "",
        "| Model | Training policy | Correct | Parseable wrong | Capped without a parseable "
        "answer | Invalid | Mean generated tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    raw = {}
    for size in ("8B", "14B"):
        pair = next(p for p in pairs if p["model"] == f"Qwen/Qwen3-{size}" and p["lr"] == 5e-5)
        for arm, label in (("uniform", "Uniform"), ("joint", "Joint logistic")):
            scores = runs[pair[arm]]["scores"][str(HOLDOUT_CAP)]
            kinds = raw[size, arm] = scores["outcomes"]
            lines.append(
                f"| {size} | {label} | {kinds['correct']} | {kinds['wrong']} | {kinds['capped']} "
                f"| {kinds['invalid']} | {scores['mean_completion_tokens']:,.0f} |"
            )
    raw_interaction = {
        k: raw["14B", "joint"][k]
        - raw["14B", "uniform"][k]
        - raw["8B", "joint"][k]
        + raw["8B", "uniform"][k]
        for k in raw["8B", "uniform"]
    }
    loss = report["exploratory_failure_contributions"]
    lines += [
        "",
        f"Of the {raw_interaction['correct']} net correct responses in the 14B minus 8B "
        f"interaction, {-raw_interaction['capped']} are accounted for by the difference in "
        "capped outcomes. The contribution from fewer capped outcomes was "
        f"{ci(loss['capped'])} percentage points and the contribution from fewer parseable "
        f"wrong answers was {ci(loss['wrong'])}. These are arithmetic contributions to the "
        "observed accuracy difference. Whether more generation time recovers the capped "
        "answers is a separate question tested at 24,576 tokens on the fresh panel.",
        "",
        "## All completed arms",
        "",
        "| Run | Sampled M tokens | Optimizer updates | Mixed groups | Held-out correct at 8k "
        "/ 12k / 16k | Generation + optimization hours |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in runs.items():
        c = row["cost"]
        hours = c["generation_hours"] + c["optimizer_hours"]
        counts = " / ".join(str(row["scores"][str(n)]["correct"]) for n in (8192, 12288, 16384))
        lines.append(
            f"| {name} | {c['tokens'] / 1e6:.2f} | {c['optimizer_updates']} | "
            f"{c['mixed_groups']:.1%} | {counts} | {hours:.2f} |"
        )
    lines += [
        "",
        "The scalar run logged one replayed update. Its committed chain agrees with the final "
        "checkpoint. The JSON records the replayed tokens and time separately from that chain.",
        "",
        "## Reproduction",
        "",
        "Run the command below from the project root with NumPy installed. It verifies the "
        "archive and each member checksum before reconstructing the full tables. The JSON "
        "lists unfinished arms separately and records base screens, available extrapolation "
        "results and per-cell counts.",
        "",
        "```bash",
        "PYTHONPATH=src python scripts/v2_closeout.py --bundle results/v2-completed-2026-11-28",
        "```",
        "",
        "To render the figure with Matplotlib, run "
        "`python scripts/v2_figures.py --closeout results/v2-completed-2026-11-28`. "
        "Figure preparation used the scientific-visualization procedure in "
        "[Kassis et al., Scientific Agent Skills (2026)](https://arxiv.org/abs/2609.00065).",
        "",
        "The full-text check uses the pinned local tokenizers. On Bouchet, pass the original "
        "v2 run directory to `--raw-runs` and the durable copy destination to `--raw-out` "
        "when running `scripts/v2_rescore_texts.py --bundle results/v2-completed-2026-11-28`.",
        "",
        "The [mixed-group replay](mixed-groups.md) scores online forecasts for the same "
        "high-learning-rate policies from the archived training groups.",
        "",
        "Compare the [historical experiment log](../../docs/v2-experiments-2026-11-15.md) and "
        "the [prospective transfer study](../v2-transfer-2026-11-28/README.md).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        verified_unpack(args.bundle, Path(temp))
        report = aggregate(Path(temp) / "v2")
    (args.bundle / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    audit_path = args.bundle / "text-rescore.json"
    text_check = json.loads(audit_path.read_text()) if audit_path.exists() else None
    (args.bundle / "README.md").write_text(render(report, text_check))
    print(
        f"{len(report['completed'])} completed runs, {len(report['matched_pairs'])} matched pairs"
    )
