"""Screen train-only configurations with the actual GRPO sampler; no weight updates."""

import argparse
import json
import os
import time
from pathlib import Path

from acg_rl.calibration import (
    CONDITIONS,
    compare_conditions,
    partition_tasks,
    probe_prompt,
    rank_screen,
    restore_calibration_inputs,
    validate_probe_rows,
)
from acg_rl.comparison import MODEL_REVISION
from acg_rl.curriculum import Benchmarks
from acg_rl.data import digest
from acg_rl.training import add_training_arguments, build_trainer, rollout_settings

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_screen(plan, selected, sampler, out, *, max_tokens, max_seconds):
    """Backend injection keeps orchestration, stopping and selection CPU-testable."""
    started = time.monotonic()
    rows, completed, ranked = [], [], []
    winner = None
    status = "incomplete"
    stop_reason = None

    def report():
        confirmation = None
        if winner and "confirm:" + winner in completed:
            confirmation = compare_conditions(
                [r for r in rows if r["stage"] == "confirm"], selected[winner]["confirm"][0].config
            )
        result = dict(
            status=status,
            stop_reason=stop_reason,
            completed_probes=completed,
            ranked_screen=ranked,
            selected_config=winner,
            confirmation=confirmation,
            ready_for_training=None,
            optimizer_updates=0,
            sampled_completion_tokens=sum(r["output_tokens"] for r in rows),
            sampled_prompt_tokens=sum(r["input_tokens"] for r in rows),
            max_sampled_tokens=max_tokens,
            budget_overshoot_tokens=max(0, sum(r["output_tokens"] for r in rows) - max_tokens),
            elapsed_seconds=time.monotonic() - started,
            target_accuracy=0.5,
            caveats=[
                "Exploratory screen, not proof of clue reasoning or GRPO learnability.",
                "Confirmation uses reserved TRAIN puzzles, not an independent final test.",
                "Wilson intervals are descriptive; repeated puzzles/structures are correlated.",
                "No-clue prompts differ; observed gain is diagnostic, not causal proof.",
                "Only the screening winner is confirmed; confirmation never changes the ranking.",
                "Review the measurements before deciding on a GRPO pilot; no automatic pass gate.",
            ],
        )
        write_json(out / "summary.json", result)
        lines = [
            "# Solver calibration",
            "",
            f"Status: {status}",
            "",
            "| Configuration | Correct | Mixed groups | Format | At cap | No clues | Random |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for item in ranked:
            a, b = item["conditions"]["clues"], item["conditions"]["no_clues"]
            lines.append(
                f"| `{item['config_key']}` | {a['accuracy']:.1%} | {a['mixed_group_rate']:.1%} "
                f"| {a['format_valid_rate']:.1%} | {a['token_limit_rate']:.1%} "
                f"| {b['accuracy']:.1%} | {item['uniform_legal_guess_accuracy']:.1%} |"
            )
        lines += [
            "",
            f"Selected configuration: `{winner}`",
            "",
            "No automatic trainability decision. Review correctness, mixed groups and controls.",
            "",
        ]
        if confirmation:
            c = confirmation["conditions"]["clues"]
            lines += [
                f"Confirmation: {c['accuracy']:.1%} correct; "
                f"{c['mixed_group_rate']:.1%} mixed groups.",
                f"Confirmation controls: "
                f"{confirmation['conditions']['no_clues']['accuracy']:.1%} without clues; "
                f"{confirmation['uniform_legal_guess_accuracy']:.1%} random-guess expectation.",
                f"Confirmation completion behavior: {c['format_valid_rate']:.1%} valid format; "
                f"{c['token_limit_rate']:.1%} at cap.",
                "",
            ]
        lines += result["caveats"]
        (out / "report.md").write_text("\n".join(lines) + "\n")
        return result

    def probe(stage, key):
        nonlocal stop_reason
        tasks = selected[key][stage]
        # Alternate condition order across rounds; sampling settings stay fixed.
        for repeat in range(plan["rounds"]):
            conditions = CONDITIONS if repeat % 2 == 0 else CONDITIONS[::-1]
            for condition in conditions:
                for offset in range(0, len(tasks), 4):
                    if sum(r["output_tokens"] for r in rows) >= max_tokens:
                        stop_reason = "sampled_token_limit"
                        return False
                    if time.monotonic() - started >= max_seconds:
                        stop_reason = "time_limit"
                        return False
                    batch = tasks[offset : offset + 4]
                    generated = sampler(batch, condition)
                    previous_groups = {r["group_id"] for r in rows}
                    records = [
                        {**r, "stage": stage, "condition": condition, "round": repeat}
                        for r in generated
                    ]
                    with (out / "samples.jsonl").open("a") as stream:
                        for row in records:
                            stream.write(json.dumps(row) + "\n")
                    rows.extend(records)
                    validate_probe_rows(generated, batch, plan["sampling"]["max_completion_length"])
                    if {r["group_id"] for r in generated} & previous_groups:
                        raise ValueError("Sampler reused a group identity")
                    report()
        completed.append(stage + ":" + key)
        print(f"Completed {stage}: {key}", flush=True)
        return True

    try:
        for key in selected:
            if not probe("screen", key):
                return report()
        configs = [items["screen"][0].config for items in selected.values()]
        ranked = rank_screen(rows, configs)
        winner = ranked[0]["config_key"] if ranked[0]["has_mixed_rewards"] else None
        # Persist the selected arm before examining reserved confirmation completions.
        write_json(out / "selection.json", dict(config_key=winner, ranked_screen=ranked))
        report()
        if winner is None:
            status, stop_reason = "completed", "no_mixed_reward_configuration"
            return report()
        if not probe("confirm", winner):
            return report()
        status, stop_reason = "completed", "planned_probes_complete"
        return report()
    except BaseException as error:
        status, stop_reason = "failed", f"{type(error).__name__}: {error}"
        report()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=Path("data/calibration-v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts-per-stage", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--task-seed", type=int, default=1042)
    parser.add_argument(
        "--prompt-version", choices=["original", "length-matched-v1"], default="original"
    )
    parser.add_argument("--max-sampled-tokens", type=int, default=600000)
    parser.add_argument("--max-seconds", type=int, default=12600)
    parser.add_argument("--prepare-only", action="store_true")
    add_training_arguments(parser)
    parser.set_defaults(revision=MODEL_REVISION)
    args = parser.parse_args()
    if args.out.exists() or min(args.rounds, args.max_sampled_tokens, args.max_seconds) < 1:
        parser.error("Use a fresh output directory and positive limits/rounds")
    if args.model != "Qwen/Qwen3-1.7B" or args.revision != MODEL_REVISION:
        parser.error("Use the pinned Qwen3-1.7B base for this calibration screen")
    if args.target_completion_tokens is not None:
        parser.error("Use --max-sampled-tokens; no optimizer steps occur in this screen")
    settings = rollout_settings(args)
    if args.benchmarks == Path("data/calibration-v1"):
        folder = ROOT / "results/calibration-2026-10-18"
        restore_calibration_inputs(
            args.benchmarks, folder / "artifacts.tar.gz", folder / "inventory.json"
        )
    benchmarks = Benchmarks.load(args.benchmarks)
    tasks = benchmarks.training_tasks
    selected = partition_tasks(tasks, args.prompts_per_stage, args.task_seed)
    args.out.mkdir(parents=True)
    args.steps = 20  # Same trainer configuration as the audit; train() is never called.
    args.data = args.benchmarks / "manifest.json"
    plan = dict(
        schema_version=1,
        purpose="train-only-learnability-calibration",
        model=args.model,
        revision=args.revision,
        seed=args.seed,
        task_seed=args.task_seed,
        sampling=settings,
        prompt_version=args.prompt_version,
        enable_thinking=False,
        rounds=args.rounds,
        prompts_per_stage=args.prompts_per_stage,
        target_accuracy=0.5,
        ranking_rule="Configurations with mixed groups first, then distance to 50% accuracy, "
        "then mixed groups per generated token; no automatic trainability gate",
        max_sampled_tokens=args.max_sampled_tokens,
        max_seconds=args.max_seconds,
        manifest_sha256=digest(args.data),
        benchmark_directory=str(args.benchmarks.resolve()),
        optimizer_updates=0,
        final_tests_scored=False,
        job_id=os.environ.get("SLURM_JOB_ID"),
        partitions={
            key: {stage: [t.to_dict() for t in group] for stage, group in parts.items()}
            for key, parts in selected.items()
        },
        maximum_planned_completions=4
        * args.rounds
        * 2
        * args.prompts_per_stage
        * (len(selected) + 1),
    )
    write_json(args.out / "plan.json", plan)
    if args.prepare_only:
        print(f"Prepared {args.out / 'plan.json'}; no model loaded.")
        return
    try:
        trainer, tokenizer = build_trainer(args, tasks)
    except BaseException as error:
        write_json(
            args.out / "startup_failure.json", dict(error=f"{type(error).__name__}: {error}")
        )
        raise
    trainer.model.train()

    def sampler(batch, condition):
        inputs = []
        for task in batch:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": probe_prompt(task, condition, args.prompt_version)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            row = dict(
                prompt=prompt,
                answer=list(task.answer),
                task_config=task.config.key,
                task_id=task.id,
            )
            inputs.extend([row] * 4)
        journal = args.out / "rollouts.jsonl"
        offset = journal.stat().st_size if journal.exists() else 0
        trainer._generate_and_score_completions(inputs)
        with journal.open() as stream:
            stream.seek(offset)
            return [json.loads(line) for line in stream]

    metadata = json.loads((args.out / "run_config.json").read_text())
    if metadata["resolved_revision"] != args.revision:
        raise RuntimeError("Loaded base model does not match the pinned revision")
    metadata.update(
        experiment="learnability-calibration-no-updates",
        prompt_version=args.prompt_version,
        conditions=list(CONDITIONS),
        dataset_sha256=benchmarks.manifest_sha256,
    )
    write_json(args.out / "run_config.json", metadata)
    result = run_screen(
        plan,
        selected,
        sampler,
        args.out,
        max_tokens=args.max_sampled_tokens,
        max_seconds=args.max_seconds,
    )
    if trainer.state.global_step != 0 or trainer.token_budget.optimizer_steps != 0:
        raise RuntimeError("Calibration must not update solver weights")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "selected_config",
                    "ready_for_training",
                    "sampled_completion_tokens",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    if result["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
