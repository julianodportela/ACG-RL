"""Screen the proposed eight-cell task grid without optimizer updates.

Samples the pinned Qwen3-1.7B base under the screen-v1 protocol on every cell,
then repeats each cell at a lower completion cap. The report separates reward
groups whose variance reflects correctness (correct versus valid wrong) from
groups dominated by capped or invalid output.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

from acg_rl.comparison import MODEL_REVISION
from acg_rl.data import digest
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.pilot import save_json
from acg_rl.pilot_runtime import evaluate_live
from acg_rl.screen import (
    GROUP_KINDS,
    cell_slug,
    prepare_cells,
    screen_cells,
    summarize_screen,
)
from acg_rl.tasks import code_space

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def read_recovered_rows(path):
    """Recover only complete rows: a crash may leave a torn final line."""
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return rows


def report_text(summary, plan):
    lines = [
        "# Multi-configuration screen (screen-v1)",
        "",
        f"Status: {summary['status']}",
        f"Stop reason: {summary['stop_reason']}",
        "",
        f"Native thinking prompt, {plan['responses']} responses per puzzle, "
        f"{plan['per_cell']} puzzles per cell.",
        "",
        "Reward-group taxonomy separates a correctness gradient (correct versus",
        "valid wrong answers) from truncation/invalid variance, which the",
        "previous run's mixed-group count conflated.",
    ]
    for cap in summary["screen"]["caps"]:
        lines += [
            "",
            f"## Completion cap {cap}",
            "",
            "| Cell | Codes | Correct | Parseable wrong | Capped | Informative groups | Tokens |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for config_key, cell in sorted(summary["screen"]["cells"][str(cap)].items()):
            config = json.loads(config_key)
            size = len(code_space(config["length"], config["symbols"], config["repeats"]))
            kinds = cell.get("group_kinds", {k: 0 for k in GROUP_KINDS})
            informative = (
                f"{kinds['correct_vs_valid_wrong']}/{cell['puzzles']}"
                if cell["completions"]
                else "0/0"
            )
            lines.append(
                f"| {cell_slug_from_dict(config)} | {size} "
                f"| {cell.get('correct_and_valid_rate', 0):.1%} "
                f"| {cell.get('valid_wrong_answers', 0)} "
                f"| {cell.get('token_limit_rate', 0):.1%} | {informative} "
                f"| {cell.get('completion_tokens', 0):,} |"
            )
    lines += [
        "",
        "Per-cell details live in `eval/cap<cap>/<cell>/report.json` and",
        "`eval/cap<cap>/<cell>/samples.jsonl`.",
        "",
        "No pass/fail threshold or automatic cell selection: this screen gathers",
        "evidence for the next decision. Eight puzzles per cell give descriptive",
        "estimates; puzzles within a cell share structures and are correlated.",
    ]
    return "\n".join(lines) + "\n"


def cell_slug_from_dict(config):
    suffix = "rep" if config["repeats"] else "norep"
    return f"l{config['length']}-s{config['symbols']}-{suffix}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-cell", type=int, default=8)
    parser.add_argument("--responses", type=int, default=4)
    parser.add_argument("--seed", type=int, default=70142)
    parser.add_argument("--cells", nargs="*", help="Cell slugs to probe, e.g. l3-s4-norep")
    parser.add_argument(
        "--caps", type=int, nargs="+", help="Full cap list; overrides base+probe caps"
    )
    parser.add_argument("--probe-caps", type=int, nargs="*", default=[4096])
    parser.add_argument("--eval-batch-size", type=int, help="Prompts per batched generate call")
    parser.add_argument("--max-sampled-tokens", type=int, default=2_500_000)
    parser.add_argument("--max-seconds", type=int, default=12600)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if (
        args.out.exists()
        or min(args.per_cell, args.responses, args.max_sampled_tokens, args.max_seconds) < 1
    ):
        parser.error("Use a fresh output directory and positive counts and limits")

    protocol = LearningProtocol(version="screen-v1")
    if args.caps:
        caps = list(args.caps)
        if any(cap < 1 for cap in caps) or len(set(caps)) != len(caps):
            parser.error("Caps must be positive and unique")
    else:
        caps = [protocol.max_completion_length]
        for cap in args.probe_caps:
            if cap < 1 or cap in caps:
                parser.error("Probe caps must be positive and differ from the base cap")
            caps.append(cap)

    configs = screen_cells()
    if args.cells is not None:
        wanted = set(args.cells)
        configs = [c for c in configs if cell_slug(c) in wanted]
        missing = wanted - {cell_slug(c) for c in configs}
        if missing or not configs:
            parser.error(f"Unknown screen cells: {sorted(missing)}")
    if args.eval_batch_size is not None and args.eval_batch_size < 1:
        parser.error("Evaluation batch size must be positive")
    cells = prepare_cells(configs, args.per_cell, args.seed)
    all_tasks = [task for tasks in cells.values() for task in tasks]
    args.out.mkdir(parents=True)
    (args.out / "tasks.jsonl").write_text(
        "".join(
            json.dumps(dict(cell=cell_slug(task.config), **task.to_dict())) + "\n"
            for tasks in cells.values()
            for task in tasks
        )
    )
    plan = dict(
        purpose="multi-configuration-screen-v1",
        protocol=asdict(protocol),
        protocol_sha256=protocol.sha256,
        model="Qwen/Qwen3-1.7B",
        revision=MODEL_REVISION,
        grid={cell_slug(c): c.key for c in configs},
        per_cell=args.per_cell,
        responses=args.responses,
        seed=args.seed,
        caps=caps,
        tasks_sha256=digest(args.out / "tasks.jsonl"),
        maximum_planned_completions=len(all_tasks) * args.responses * len(caps),
        max_sampled_tokens=args.max_sampled_tokens,
        max_seconds=args.max_seconds,
        optimizer_updates=0,
        job_id=os.environ.get("SLURM_JOB_ID"),
    )
    save_json(args.out / "plan.json", plan)
    if args.prepare_only:
        print(f"Prepared {len(all_tasks)} puzzles; no model loaded. Plan: {args.out / 'plan.json'}")
        return

    started = time.monotonic()
    deadline = started + args.max_seconds
    training_args = SimpleNamespace(
        out=args.out,
        data=args.out / "tasks.jsonl",
        model=plan["model"],
        revision=plan["revision"],
        seed=args.seed,
        steps=20,  # Shared audit configuration; train() is never called.
        target_completion_tokens=20 * 16 * protocol.max_completion_length,
        lr_scheduler_type="constant",
        max_completion_length=protocol.max_completion_length,
        temperature=protocol.temperature,
        top_p=protocol.top_p,
        top_k=protocol.top_k,
    )
    try:
        from acg_rl.training import build_trainer

        trainer, tokenizer = build_trainer(training_args, all_tasks, protocol=protocol)
    except BaseException as error:
        save_json(
            args.out / "startup_failure.json",
            dict(error=f"{type(error).__name__}: {error}"),
        )
        raise
    metadata = json.loads((args.out / "run_config.json").read_text())
    if metadata["resolved_revision"] != plan["revision"]:
        raise RuntimeError("Pinned model revision mismatch")
    metadata.update(experiment="multi-configuration-screen-no-updates", caps=caps)
    save_json(args.out / "run_config.json", metadata)

    evaluations = {}
    state = dict(status="running", stop_reason=None, sampled_tokens=0)

    def save_summary():
        screen = summarize_screen(evaluations)
        summary = dict(
            status=state["status"],
            stop_reason=state["stop_reason"],
            optimizer_updates=0,
            screen=screen,
            sampled_completion_tokens=screen["sampled_completion_tokens"],
            elapsed_seconds=time.monotonic() - started,
        )
        save_json(args.out / "summary.json", summary)
        (args.out / "report.md").write_text(report_text(summary, plan))
        return summary

    save_summary()
    try:
        for cap in caps:
            probe = replace(
                protocol,
                max_completion_length=cap,
                evaluation_samples=args.responses,
            )
            for config in configs:
                if state["sampled_tokens"] >= args.max_sampled_tokens:
                    state.update(status="incomplete", stop_reason="sampled_token_limit")
                    print(json.dumps(save_summary(), indent=2), flush=True)
                    raise SystemExit(2)
                if time.monotonic() >= deadline:
                    state.update(status="incomplete", stop_reason="walltime_limit")
                    print(json.dumps(save_summary(), indent=2), flush=True)
                    raise SystemExit(2)
                label = f"cap{cap}/{cell_slug(config)}"
                print(f"Evaluating {label}", flush=True)
                report = evaluate_live(
                    trainer,
                    tokenizer,
                    probe,
                    cells[config.key],
                    args.out / "eval" / label,
                    condition="clues",
                    deadline=deadline,
                    token_limit=args.max_sampled_tokens - state["sampled_tokens"],
                    batch_size=args.eval_batch_size,
                )
                evaluations[(cap, config.key)] = dict(
                    tasks=cells[config.key],
                    rows=read_rows(args.out / "eval" / label / "samples.jsonl"),
                )
                state["sampled_tokens"] += report["metrics"].get("completion_tokens", 0)
                if report["status"] != "completed":
                    state.update(status="incomplete", stop_reason=report["stop_reason"])
                    print(json.dumps(save_summary(), indent=2), flush=True)
                    raise SystemExit(2)
                save_summary()
        state.update(status="completed", stop_reason="planned_probes_complete")
        summary = save_summary()
    except SystemExit:
        raise
    except BaseException as error:
        # Preserve samples a failed cell wrote before raising so its cost is counted.
        for cap in caps:
            for config in configs:
                key = (cap, config.key)
                rows = read_recovered_rows(
                    args.out / "eval" / f"cap{cap}" / cell_slug(config) / "samples.jsonl"
                )
                if rows and key not in evaluations:
                    evaluations[key] = dict(tasks=cells[config.key], rows=rows)
        state.update(status="failed", stop_reason=f"{type(error).__name__}: {error}")
        save_summary()
        raise
    if trainer.state.global_step or trainer.token_budget.optimizer_steps:
        raise RuntimeError("The screen must not update weights")
    print(json.dumps({k: summary[k] for k in ("status", "sampled_completion_tokens")}, indent=2))
    if summary["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
