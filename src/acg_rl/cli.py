import argparse
import json
from pathlib import Path

from acg_rl.data import prepare
from acg_rl.evaluation import (
    HFSolver,
    evaluate,
    invalid_solver,
    learning_value,
    oracle,
    save_report,
)


def main():
    parser = argparse.ArgumentParser(description="Adaptive curriculum research tools")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("prepare", help="Freeze disjoint datasets and a hashed manifest")
    generate.add_argument("--config", type=Path, default=Path("configs/default.json"))
    generate.add_argument("--out", type=Path, required=True)
    baseline = sub.add_parser("evaluate", help="Run exact-answer baseline evaluation")
    baseline.add_argument("--data", type=Path, required=True)
    baseline.add_argument("--backend", choices=["oracle", "invalid", "hf"], required=True)
    baseline.add_argument("--model", default="Qwen/Qwen3-1.7B")
    baseline.add_argument("--revision", help="Pin a Hugging Face commit for reproducible runs")
    baseline.add_argument("--max-new-tokens", type=int, default=256)
    baseline.add_argument("--seed", type=int, default=42)
    baseline.add_argument(
        "--prompt-version", choices=["original", "length-matched-v1"], default="original"
    )
    baseline.add_argument("--output", type=Path, required=True)
    signal = sub.add_parser("learning-value", help="Compare paired hard-dev reports")
    signal.add_argument("--before", type=Path, required=True)
    signal.add_argument("--after", type=Path, required=True)
    signal.add_argument("--training-tokens", type=int, required=True)
    signal.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare(args.config, args.out)
        print(json.dumps(manifest["artifacts"], indent=2))
    elif args.command == "evaluate":
        if args.output.exists():
            parser.error("Output exists; choose a new report path")
        if args.backend == "hf":
            solver = HFSolver(
                args.model, args.revision, args.max_new_tokens, args.seed, args.prompt_version
            )
        else:
            solver = oracle if args.backend == "oracle" else invalid_solver
        metadata = {
            "backend": args.backend,
            "model": args.model if args.backend == "hf" else None,
            "revision": args.revision,
            "resolved_revision": getattr(solver, "resolved_revision", None),
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "enable_thinking": False,
            "do_sample": False,
            "prompt_version": args.prompt_version,
            "cudnn_sdp_enabled": getattr(solver, "cudnn_sdp_enabled", None),
        }
        report = evaluate(args.data, solver, metadata)
        save_report(report, args.output)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "count",
                        "accuracy",
                        "accuracy_ci95",
                        "format_valid_rate",
                        "output_tokens",
                    )
                },
                indent=2,
            )
        )
    else:
        value = learning_value(
            json.loads(args.before.read_text()),
            json.loads(args.after.read_text()),
            args.training_tokens,
        )
        save_report(value, args.output)
        print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
