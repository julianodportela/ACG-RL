"""Compare evaluate_live runs across completion caps with paired intervals.

The first --eval is the baseline (e.g. a screen or the plain ablation arm);
every later --eval is compared against it. Each saved completion is rescored
as if it had been cut at each cap, separating "solves more puzzles" from
"finishes faster", and every delta gets a paired bootstrap interval over
puzzles (same puzzles and sampling seeds in both runs; evaluation noise only).
"""

import argparse
import os
from pathlib import Path

from acg_rl.evaluation import paired_delta, save_report
from acg_rl.pilot_runtime import cap_task_scores

MODEL = os.environ.get("ACG_MODEL", "Qwen/Qwen3-1.7B")
REVISION = os.environ.get("ACG_MODEL_REVISION")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", dest="evals", type=Path, action="append", required=True)
    parser.add_argument("--caps", type=int, nargs="+", default=[4096, 8192, 12288])
    parser.add_argument("--tokenizer", default=MODEL)
    parser.add_argument("--tokenizer-revision", default=REVISION)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.evals) < 2:
        parser.error("Give a baseline and at least one arm to compare")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    per_eval = {}
    baseline_name = None
    for directory in args.evals:
        name = directory.name
        if name in per_eval:
            name = f"{directory.parent.name}/{directory.name}"
        if name in per_eval:
            parser.error(f"Evaluation directories collide on name: {directory}")
        if baseline_name is None:
            baseline_name = name
        per_eval[name] = {
            "dir": str(directory),
            "scores": cap_task_scores(directory, tokenizer, args.caps),
        }
    baseline = per_eval[baseline_name]["scores"]
    table, deltas = [], []
    for name, entry in per_eval.items():
        for cap in [*args.caps, None]:
            label = cap if cap is not None else "full"
            score = sum(entry["scores"][cap].values()) / len(entry["scores"][cap])
            entry.setdefault("macro", {})[label] = score
            table.append((name, label, score))
            if name != baseline_name:
                deltas.append(
                    dict(
                        arm=name,
                        cap=cap,
                        **paired_delta(baseline[cap], entry["scores"][cap]),
                    )
                )
    for name, cap, score in table:
        print(f"{name:>24} cap={cap!s:>5}  score={score:.3f}")
    for row in deltas:
        print(
            f"{row['arm']:>24} cap={row['cap']!s:>5}  "
            f"delta={row['delta']:+.3f} {row['delta_ci95_bootstrap']}  n={row['pairs']}"
        )
    save_report(
        dict(
            baseline=baseline_name,
            caps=args.caps,
            evals={
                name: {"dir": entry["dir"], "macro": entry["macro"]}
                for name, entry in per_eval.items()
            },
            deltas=deltas,
        ),
        args.out,
    )


if __name__ == "__main__":
    main()
