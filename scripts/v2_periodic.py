"""Paired comparison of the periodic (in-training) evaluations.

Periodic evaluations use the first 8 puzzles of every cell with 2 samples each at the training
cap. Every arm and the base screen share puzzles and sampling seeds, so differences are
bootstrapped over puzzles within cells. The base model is scored within the training cap
(prefix-scored screen rows). The reference arm is the same model's uniform arm at the same
learning rate and the same step. Intervals cover evaluation noise only.
"""

import argparse
from pathlib import Path

from v2_report import (
    SCRATCH,
    arm_label,
    load_json,
    macro,
    paired_bootstrap,
    puzzle_means,
    read_rows,
    screen_name,
)

OOD = {"L2S5NO8", "L2S6RO0", "L3S4NO8", "L3S5RO0", "L4S4RO8", "L4S5NO0"}


def fmt(result):
    if not result:
        return "n/a"
    return f"{result['diff']:+.3f} [{result['lo']:+.3f}, {result['hi']:+.3f}]"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=SCRATCH / "runs")
    args = p.parse_args()
    runs = {}
    for run in sorted(args.runs_dir.glob("v2-*")):
        config = load_json(run / "config.json")
        if config and (run / "eval").exists():
            runs[run.name] = (config, run)
    by_group = {}
    for name, (config, run) in runs.items():
        by_group.setdefault((config["model"], config.get("lr")), []).append((name, config, run))
    for (model, lr), members in sorted(by_group.items()):
        screen = args.runs_dir / screen_name(model) / "eval"
        if not (screen / "summary.json").exists():
            continue
        base_all = puzzle_means(read_rows(screen, cap=12288))
        zones = load_json(screen / "summary.json")["cells"]
        uniform = next((m for m in members if m[1]["arm"] == "uniform"), None)
        steps = sorted(
            {int(d.name.split("_")[1]) for _, _, r in members for d in (r / "eval").glob("step_*")}
        )
        print(f"\n=== {model.split('/')[-1]}  lr={lr}")
        for step in steps:
            label = f"step_{step:05d}"
            ref = None
            if uniform and (uniform[2] / "eval" / label / "summary.json").exists():
                ref = puzzle_means(read_rows(uniform[2] / "eval" / label))
            for _name, config, run in sorted(members, key=lambda m: m[1]["arm"] != "uniform"):
                path = run / "eval" / label
                if not (path / "summary.json").exists():
                    continue
                means = puzzle_means(read_rows(path))
                cells = sorted(means)
                train = [c for c in cells if c not in OOD]
                ood = [c for c in cells if c in OOD]
                learnable = [c for c in train if zones[c]["acc"] <= 0.9]
                base = {
                    c: {t: base_all[c][t] for t in means[c] if t in base_all[c]} for c in base_all
                }
                vs_base = paired_bootstrap(means, base, train)
                line = (
                    f"step {step:3d} {arm_label(config):22s} train {macro(means, train):.3f} "
                    f"ood {macro(means, ood):.3f} | vs base train {fmt(vs_base)}"
                    f" learnable {fmt(paired_bootstrap(means, base, learnable))}"
                    f" ood {fmt(paired_bootstrap(means, base, ood))}"
                )
                if ref is not None and config["arm"] != "uniform":
                    line += (
                        f" | vs uniform train {fmt(paired_bootstrap(means, ref, train))}"
                        f" ood {fmt(paired_bootstrap(means, ref, ood))}"
                    )
                print(line)


if __name__ == "__main__":
    main()
