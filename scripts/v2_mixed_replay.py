"""Predict mixed rollout groups one update ahead on the four historical high-LR Qwen3 runs."""

import argparse
import gzip
import itertools
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

from v2_closeout import verified_unpack

from acg_rl.v2.curricula import make_selector
from acg_rl.v2.evidence import evaluation, panel_ids
from acg_rl.v2.space import parse_cell


def frozen_mixing(ev, cells):
    observed, exchangeable = [], []
    g = ev["samples"]
    for cell in cells:
        successes = list(ev["scores"][ev["caps"][-1]][cell].values())
        n = g * len(successes)
        s = sum(successes)
        # Exact expectation after permuting the observed success labels within the cell.
        exchangeable.append(1 - (math.comb(s, g) + math.comb(n - s, g)) / math.comb(n, g))
        observed.append(sum(0 < x < g for x in successes) / len(successes))
    return dict(observed=sum(observed) / len(cells), exchangeable=sum(exchangeable) / len(cells))


def replay(run, panel):
    cfg = json.loads((run / "config.json").read_text())
    log = {
        x["step"]: x for x in map(json.loads, (run / "train_log.jsonl").read_text().splitlines())
    }
    names, g = cfg["train_cells"], cfg["group"]
    cells = {n: parse_cell(n) for n in names}
    settings = dict(
        decay=cfg["sel_decay"],
        exploration=cfg["sel_exploration"],
        temperature=cfg["sel_temperature"],
        seed=cfg["seed"] + 104729,
    )
    success = make_selector("joint_lr", list(cells.values()), **settings)
    mixed = make_selector("mixed_lr", list(cells.values()), **settings)
    losses, predicted = Counter(), Counter()
    n_groups = n_mixed = steps = 0
    past_yes = past_n = 0.0
    with gzip.open(run / "rollout_outcomes.jsonl.gz", "rt") as rows:
        for step, group in itertools.groupby(map(json.loads, rows), key=lambda r: r["step"]):
            steps += 1
            batch = list(group)
            if step != steps or len(batch) != cfg["prompts_per_step"] * g:
                raise ValueError(f"{run}: nonconsecutive step or incomplete groups at {step}")
            if sum(r["n_tokens"] for r in batch) != log[step]["step_tokens"]:
                raise ValueError(f"{run}: uncommitted rollout data at {step}")
            est_p = dict(zip(names, success.estimates(), strict=True))
            est_mix = dict(zip(names, mixed.estimates(), strict=True))
            outcomes, step_yes = [], 0
            for i in range(0, len(batch), g):
                chunk = batch[i : i + g]
                name, task = chunk[0]["cell"], chunk[0]["task_id"]
                if any(
                    (r["cell"], r["task_id"], r["sample"]) != (name, task, j)
                    for j, r in enumerate(chunk)
                ):
                    raise ValueError(f"{run}: broken puzzle group at {step}")
                rewards = [r["reward"] for r in chunk]
                if not all(v in (0, 1) for v in rewards):
                    raise ValueError("Expected binary puzzle outcomes")
                y = int(0 < sum(rewards) < g)
                p = est_p[name]
                forecasts = dict(
                    binomial=1 - p**g - (1 - p) ** g,
                    pooled=(past_yes + 1) / (past_n + 2),
                    direct=est_mix[name],
                )
                for method, prob in forecasts.items():
                    losses[method] += (prob - y) ** 2
                    predicted[method] += prob
                outcomes.append((cells[name], rewards))
                step_yes += y
            if step_yes != log[step]["informative_groups"]:
                raise ValueError(f"{run}: raw groups disagree with the training ledger")
            success.update(outcomes)
            mixed.update(outcomes)
            if cfg["arm"] == "joint_lr":
                # This is the original estimator fitted to the same past step, rounded in the log.
                if (
                    max(
                        abs(p - log[step]["estimates"][name])
                        for name, p in zip(names, success.estimates(), strict=True)
                    )
                    > 0.000051
                ):
                    raise ValueError(f"{run}: historical selector replay diverged at {step}")
            past_yes = cfg["sel_decay"] * past_yes + step_yes
            past_n = cfg["sel_decay"] * past_n + len(outcomes)
            n_groups += len(outcomes)
            n_mixed += step_yes
    if set(log) != set(range(1, steps + 1)):
        raise ValueError("Rollout journal and training ledger have different update counts")
    ev = evaluation(run / "eval/final", panel, cfg["final_eval_samples"], cfg["final_eval_cap"])
    return dict(
        groups=n_groups,
        mixed_groups=n_mixed,
        observed=n_mixed / n_groups,
        brier={k: v / n_groups for k, v in losses.items()},
        mean_prediction={k: v / n_groups for k, v in predicted.items()},
        frozen_heldout=frozen_mixing(ev, cfg["ood_cells"]),
    )


def render(results):
    n = sum(d["groups"] for d in results.values())
    averages = {
        k: sum(d["groups"] * d["brier"][k] for d in results.values()) / n
        for k in ("binomial", "pooled", "direct")
    }
    lines = [
        "# Predicting which puzzles produce mixed rollout groups",
        "",
        "This retrospective replay uses all training groups from the 8B and 14B uniform "
        "and adaptive runs at learning rate 5e-5. Each prediction precedes access to that "
        "update's rewards. The original adaptive logits are reproduced to the precision "
        "of the saved training log. Lower Brier scores indicate better forecasts.",
        "",
        "| Run | Mixed / total groups | Binomial Brier | Pooled Brier | Direct Brier |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, d in results.items():
        b = d["brier"]
        lines.append(
            f"| {name} | {d['mixed_groups']} / {d['groups']} | {b['binomial']:.4f} "
            f"| {b['pooled']:.4f} | {b['direct']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Across {n:,} observed groups, the sample-weighted Brier scores were "
            f"{averages['binomial']:.4f} for the binomial forecast, "
            f"{averages['pooled']:.4f} for the pooled forecast and "
            f"{averages['direct']:.4f} for the direct forecast.",
        ]
    )
    lines += [
        "",
        "The binomial model uses the existing logistic success estimate for each cell "
        "and the exact eight-draw formula. The pooled model predicts from the decayed "
        "global mixed rate. The direct model uses the same attribute interactions as the "
        "existing logistic selector, with one mixed-group label per puzzle. All models "
        "start from empty training evidence. The analysis measures forecasting performance "
        "under the recorded policies. A change in held-out solving requires a training comparison.",
        "",
        "## Within-cell variation at the final checkpoint",
        "",
        "Each held-out cell has 24 puzzles with four evaluation responses per puzzle. "
        "The reference column is the exact expected mixed fraction after randomly assigning "
        "the observed binary outcomes within each cell, conditional on its success total. "
        "The observed column keeps attempts grouped by their actual puzzle.",
        "",
        "| Run | Observed mixed | Expected after within-cell permutation |",
        "|---|---:|---:|",
    ]
    for name, d in results.items():
        f = d["frozen_heldout"]
        lines.append(f"| {name} | {f['observed']:.2%} | {f['exchangeable']:.2%} |")
    lines += [
        "",
        "Rebuild from the project root with NumPy installed.",
        "",
        "```bash",
        "PYTHONPATH=src python scripts/v2_mixed_replay.py --bundle results/v2-completed-2026-11-28",
        "```",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        verified_unpack(args.bundle, root)
        panel = panel_ids(root / "v2/space/eval_v1.jsonl")
        results = {}
        for size in ("8b", "14b"):
            for arm in ("uniform", "joint_lr"):
                name = f"v2-{size}-lr5e5-{arm}"
                results[name] = replay(root / "v2/runs" / name, panel)
                print(name, results[name], flush=True)
    (args.bundle / "mixed-groups.md").write_text(render(results))
    (args.bundle / "mixed-groups.json").write_text(json.dumps(results, indent=2) + "\n")
