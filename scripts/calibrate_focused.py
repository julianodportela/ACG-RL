"""Repeat one selected configuration on all original train puzzles and fresh puzzles."""

import argparse
import json
import os
import time
from pathlib import Path

from acg_rl.calibration import (
    CONDITIONS,
    make_probe_sampler,
    restore_calibration_inputs,
    validate_probe_rows,
)
from acg_rl.comparison import MODEL_REVISION
from acg_rl.curriculum import Benchmarks
from acg_rl.data import digest
from acg_rl.focused_calibration import FOCUS, describe_cohorts, prepare_cohorts, summarize_focus
from acg_rl.training import add_training_arguments, build_trainer, rollout_settings

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def report_text(summary):
    def cell(metrics, name, percent=True):
        return f"{metrics[name]:.1%}" if percent else str(metrics[name])

    lines = [
        "# Focused solver calibration",
        "",
        f"Status: {summary['status']}",
        "",
        "Length 2, symbols 0/1/2, repeats allowed. Original prompt and sampling unchanged.",
        "",
        "| Puzzles | Samples with clues | Correct | Mixed groups | No clues | Format | Cap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, conditions in summary["cohorts"].items():
        if "clues" not in conditions:
            continue
        m = conditions["clues"]
        baseline = (
            f"{conditions['no_clues']['accuracy']:.1%}" if "no_clues" in conditions else "pending"
        )
        lines.append(
            f"| {name} | {m['completions']} | {m['accuracy']:.1%} "
            f"| {m['mixed_group_rate']:.1%} | {baseline} "
            f"| {m['format_valid_rate']:.1%} | {m['token_limit_rate']:.1%} |"
        )
    lines += [
        "",
        "Uniform legal-code guessing averages 11.1% correct.",
        "",
        "## Clue patterns",
        "",
        "Patterns were defined from the puzzle inputs, before sampling or scores.",
        "",
        "| Puzzles | Pattern | Planned puzzles | Samples | Correct | Mixed groups |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, patterns in summary["patterns"].items():
        for pattern, entry in patterns.items():
            if "clues" in entry["conditions"]:
                m = entry["conditions"]["clues"]
                lines.append(
                    f"| {name} | {pattern} | {entry['planned_puzzles']} "
                    f"| {m['completions']} | {m['accuracy']:.1%} "
                    f"| {m['mixed_group_rate']:.1%} |"
                )
    lines += [
        "",
        "`zero_feedback_suffices`: the clues with zero exact and zero misplaced matches",
        "alone eliminate enough symbols to determine one code. `other_feedback_needed`:",
        "those clues alone do not determine the answer; other feedback must be used.",
        "",
        "## Per-puzzle results",
        "",
        "| Puzzles | ID prefix | Pattern | Correct / samples | Mixed groups | No clues |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for item in summary["per_puzzle"]:
        c = item["conditions"].get("clues")
        if c:
            control = item["conditions"].get("no_clues")
            baseline = cell(control, "accuracy") if control else "pending"
            lines.append(
                f"| {item['cohort']} | {item['task_id'][:12]} | {item['pattern']} "
                f"| {c['correct']}/{c['completions']} | {c['mixed_groups']}/{c['groups']} "
                f"| {baseline} |"
            )
    lines += [
        "",
        f"Generated completion tokens: {summary['sampled_completion_tokens']:,}.",
        f"Optimizer updates: {summary['optimizer_updates']}.",
        "",
        summary["structures"]["note"],
        "",
        "No pass/fail threshold, trainability claim, or automatic training decision.",
        "Review replay and fresh results separately. Per-prompt intervals in summary.json",
        "are descriptive; repeated/equivalent puzzles are correlated. No-clue prompts",
        "differ in wording and length, so that comparison is diagnostic rather than proof.",
    ]
    return "\n".join(lines) + "\n"


def run_focus(
    cohorts, sampler, out, *, rounds=4, completion_cap=2048, max_tokens=1600000, max_seconds=12600
):
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Use a positive repetition count")
    started = time.monotonic()
    rows, status, stop_reason = [], "incomplete", None

    def save():
        summary = summarize_focus(rows, cohorts, rounds)
        summary.update(
            status=status,
            stop_reason=stop_reason,
            sampled_completion_tokens=sum(r["output_tokens"] for r in rows),
            sampled_prompt_tokens=sum(r["input_tokens"] for r in rows),
            elapsed_seconds=time.monotonic() - started,
            max_sampled_tokens=max_tokens,
            max_seconds=max_seconds,
            budget_overshoot_tokens=max(0, sum(r["output_tokens"] for r in rows) - max_tokens),
        )
        save_json(out / "summary.json", summary)
        (out / "report.md").write_text(report_text(summary))
        return summary

    save()
    try:
        for repeat in range(rounds):
            conditions = CONDITIONS if repeat % 2 == 0 else CONDITIONS[::-1]
            for name, tasks in cohorts.items():
                for condition in conditions:
                    for start in range(0, len(tasks), 4):
                        if sum(r["output_tokens"] for r in rows) >= max_tokens:
                            stop_reason = "sampled_token_limit"
                            return save()
                        if time.monotonic() - started >= max_seconds:
                            stop_reason = "time_limit"
                            return save()
                        batch = tasks[start : start + 4]
                        generated = sampler(batch, condition)
                        previous = {r["group_id"] for r in rows}
                        records = [
                            {**r, "cohort": name, "condition": condition, "round": repeat}
                            for r in generated
                        ]
                        with (out / "samples.jsonl").open("a") as stream:
                            for row in records:
                                stream.write(json.dumps(row) + "\n")
                        # Charge and retain failed batches too; validation failure stops this run.
                        rows.extend(records)
                        validate_probe_rows(generated, batch, completion_cap)
                        if previous & {r["group_id"] for r in generated}:
                            raise ValueError("Sampler reused a prompt-group identity")
                        save()
            print(f"Completed repetition {repeat + 1}/{rounds}", flush=True)
        status, stop_reason = "completed", "planned_probes_complete"
        return save()
    except BaseException as error:
        status, stop_reason = "failed", f"{type(error).__name__}: {error}"
        # A malformed batch may also be unsummarizable. Always preserve its raw journal.
        try:
            save()
        except (ValueError, KeyError):
            save_json(
                out / "summary.json",
                dict(
                    status=status,
                    stop_reason=stop_reason,
                    optimizer_updates=0,
                    sampled_completion_tokens=sum(r["output_tokens"] for r in rows),
                ),
            )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=Path("data/calibration-v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fresh-puzzles", type=int, default=16)
    parser.add_argument("--generation-seed", type=int, default=2042)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--max-sampled-tokens", type=int, default=1600000)
    parser.add_argument("--max-seconds", type=int, default=12600)
    parser.add_argument("--prepare-only", action="store_true")
    add_training_arguments(parser)
    parser.set_defaults(revision=MODEL_REVISION, seed=43)
    args = parser.parse_args()
    if args.out.exists() or min(args.rounds, args.max_sampled_tokens, args.max_seconds) < 1:
        parser.error("Use a fresh output directory and positive repetition/limit values")
    if args.model != "Qwen/Qwen3-1.7B" or args.revision != MODEL_REVISION:
        parser.error("Keep the same pinned base model as the first calibration")
    settings = rollout_settings(args)
    if args.target_completion_tokens is not None:
        parser.error("Use --max-sampled-tokens; there are no optimizer updates")
    if args.benchmarks == Path("data/calibration-v1"):
        folder = ROOT / "results/calibration-2026-10-18"
        restore_calibration_inputs(
            args.benchmarks, folder / "artifacts.tar.gz", folder / "inventory.json"
        )
    benchmarks = Benchmarks.load(args.benchmarks)
    cohorts = prepare_cohorts(benchmarks, args.fresh_puzzles, args.generation_seed)
    args.out.mkdir(parents=True)
    tasks = [task for group in cohorts.values() for task in group]
    args.data = args.out / "tasks.jsonl"
    args.data.write_text(
        "".join(
            json.dumps(dict(split="calibration", cohort=name, **t.to_dict())) + "\n"
            for name, group in cohorts.items()
            for t in group
        )
    )
    plan = dict(
        purpose="focused-calibration-follow-up-to-32713133",
        config_key=FOCUS.key,
        model=args.model,
        revision=args.revision,
        seed=args.seed,
        generation_seed=args.generation_seed,
        sampling=settings,
        rounds=args.rounds,
        prompt_version="original",
        enable_thinking=False,
        manifest_sha256=benchmarks.manifest_sha256,
        tasks_sha256=digest(args.data),
        cohorts={name: [t.to_dict() for t in group] for name, group in cohorts.items()},
        descriptions=describe_cohorts(cohorts),
        target_accuracy=0.5,
        maximum_planned_completions=len(tasks) * args.rounds * 4 * len(CONDITIONS),
        max_sampled_tokens=args.max_sampled_tokens,
        max_seconds=args.max_seconds,
        optimizer_updates=0,
        final_tests_scored=False,
        job_id=os.environ.get("SLURM_JOB_ID"),
    )
    save_json(args.out / "plan.json", plan)
    if args.prepare_only:
        print(f"Prepared {len(tasks)} puzzles; no model loaded. Plan: {args.out / 'plan.json'}")
        return
    args.steps = 20  # Shared audit configuration; train() is never called.
    try:
        trainer, tokenizer = build_trainer(args, tasks)
    except BaseException as error:
        save_json(args.out / "startup_failure.json", dict(error=f"{type(error).__name__}: {error}"))
        raise
    metadata = json.loads((args.out / "run_config.json").read_text())
    if metadata["resolved_revision"] != args.revision:
        raise RuntimeError("Pinned model revision mismatch")
    metadata.update(
        experiment="focused-calibration-no-updates",
        prompt_version="original",
        benchmark_manifest_sha256=benchmarks.manifest_sha256,
        conditions=list(CONDITIONS),
    )
    save_json(args.out / "run_config.json", metadata)
    trainer.model.train()
    summary = run_focus(
        cohorts,
        make_probe_sampler(trainer, tokenizer, args.out),
        args.out,
        rounds=args.rounds,
        completion_cap=args.max_completion_length,
        max_tokens=args.max_sampled_tokens,
        max_seconds=args.max_seconds,
    )
    if trainer.state.global_step or trainer.token_budget.optimizer_steps:
        raise RuntimeError("Focused calibration must not update weights")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "status",
                    "completions",
                    "sampled_completion_tokens",
                    "optimizer_updates",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    if summary["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
