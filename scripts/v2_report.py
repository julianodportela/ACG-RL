"""Aggregate v2 runs: equal-budget comparison, curves, selector behavior, per-cell gains."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-v2")


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_summary(path):
    return json.loads(path.read_text()) if path.exists() else None


def macro(cells, names):
    vals = [cells[n]["acc"] for n in names if n in cells]
    return sum(vals) / len(vals) if vals else None


def run_report(run: Path, base_cells: dict | None):
    config = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    log = {row["step"]: row for row in load_jsonl(run / "train_log.jsonl")}  # dedupe resumed steps
    rows = [log[k] for k in sorted(log)]
    train_names = set(config.get("train_cells", []))
    out = dict(
        run=run.name,
        arm=config.get("arm"),
        model=config.get("model"),
        gpu=config.get("gpu"),
        steps=rows[-1]["step"] if rows else 0,
        tokens=rows[-1]["tokens"] if rows else 0,
        done=(run / "DONE").exists(),
    )
    if rows:
        tail = rows[-20:]
        out.update(
            train_reward_last20=sum(r["reward"] for r in tail) / len(tail),
            informative_frac_last20=sum(r["informative_groups"] for r in tail)
            / sum(len(r["cell_rewards"]) and 16 for r in tail),
            mean_len_last20=sum(r["mean_len"] for r in tail) / len(tail),
            sec_per_step=sum(r["gen_seconds"] + r["train_seconds"] for r in tail) / len(tail),
        )
    curve = []
    for path in sorted((run / "eval").glob("step_*/summary.json")):
        summary = load_summary(path)
        step = int(path.parent.name.split("_")[1])
        tokens = log.get(step, {}).get("tokens")
        curve.append(
            dict(
                step=step,
                tokens=tokens,
                macro_train=macro(summary["cells"], train_names),
                macro_ood=macro(summary["cells"], set(summary["cells"]) - train_names),
            )
        )
    out["curve"] = curve
    final = load_summary(run / "eval" / "final" / "summary.json")
    if final:
        cells = final["cells"]
        out.update(
            final_macro_train=macro(cells, train_names),
            final_macro_ood=macro(cells, set(cells) - train_names),
            final_macro_all=final["macro_acc"],
            final_capped=sum(c["capped"] for c in cells.values()) / len(cells),
        )
        if base_cells:
            out["gain_train"] = out["final_macro_train"] - macro(base_cells, train_names)
            out["gain_ood"] = out["final_macro_ood"] - macro(base_cells, set(cells) - train_names)
            out["per_cell_gain"] = {
                n: round(cells[n]["acc"] - base_cells[n]["acc"], 4)
                for n in sorted(cells)
                if n in base_cells
            }
    # Where did each selector spend its samples?
    spend = defaultdict(int)
    for r in rows:
        for name, count in r.get("sampled", {}).items():
            spend[name] += count
    total = sum(spend.values()) or 1
    out["sample_share"] = {
        n: round(c / total, 4) for n, c in sorted(spend.items(), key=lambda x: -x[1])
    }
    return out


def _fmt(record, key, spec):
    value = record.get(key)
    return spec.format(value) if isinstance(value, (int, float)) else "-"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="*", default=None, help="Run dir names (default: all v2-*)")
    p.add_argument("--base", default="screen-qwen3-1.7b", help="Screen run for the base model")
    p.add_argument("--out", type=Path, default=SCRATCH / "report.json")
    args = p.parse_args()
    base = load_summary(SCRATCH / "runs" / args.base / "eval" / "summary.json")
    base_cells = base["cells"] if base else None
    runs = (
        [SCRATCH / "runs" / r for r in args.runs]
        if args.runs
        else sorted(p for p in (SCRATCH / "runs").glob("v2-*") if p.is_dir())
    )
    reports = [run_report(r, base_cells) for r in runs if (r / "train_log.jsonl").exists()]
    args.out.write_text(json.dumps(reports, indent=2))
    columns = [
        ("steps", "steps", "{:d}"),
        ("Mtok", "mtok", "{:.1f}"),
        ("rew20", "train_reward_last20", "{:.3f}"),
        ("inf20", "informative_frac_last20", "{:.3f}"),
        ("s/step", "sec_per_step", "{:.0f}"),
        ("final_tr", "final_macro_train", "{:.3f}"),
        ("final_ood", "final_macro_ood", "{:.3f}"),
        ("gain_tr", "gain_train", "{:+.3f}"),
        ("gain_ood", "gain_ood", "{:+.3f}"),
    ]
    print(f"{'run':24s} " + " ".join(f"{label:>9s}" for label, _, _ in columns))
    for r in reports:
        r["mtok"] = r["tokens"] / 1e6
        cells = " ".join(f"{_fmt(r, key, spec):>9s}" for _, key, spec in columns)
        print(f"{r['run']:24s} {cells}")
        for point in r["curve"]:
            print(
                f"    eval step {point['step']:4d} tok={point['tokens']} "
                f"train={point['macro_train']} ood={point['macro_ood']}"
            )
        print(f"    top sample share: {list(r['sample_share'].items())[:6]}")
    if base:
        print(f"base ({args.base}): macro_all={base['macro_acc']:.3f}")
        print(f"base macro at prefix caps: {base.get('macro_acc_at_cap')}")


if __name__ == "__main__":
    main()
