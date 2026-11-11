"""Ordinary GRPO pilot and paired final-answer prompt check."""

import argparse
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from acg_rl.comparison import MODEL_REVISION
from acg_rl.data import digest
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.pilot import metrics, prepare_data, save_json
from acg_rl.pilot_final_test import (
    snapshot_final_test,
    validate_final_test,
    write_final_test_report,
)
from acg_rl.pilot_prompt_check import prompt_arms, prompt_diagnostics
from acg_rl.pilot_resume import (
    load_resume,
    stage_resume,
    verify_environment,
    verify_restored_trainer,
)
from acg_rl.pilot_runtime import adapter_digest, compare_reports, evaluate_live, unchanged_control
from acg_rl.protocol import SolverProtocol
from acg_rl.training import build_trainer, summarize_rollouts

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def identity(protocol, dataset_hash, model, revision, model_hash):
    return dict(
        protocol_sha256=protocol.sha256,
        dataset_manifest_sha256=dataset_hash,
        model=model,
        revision=revision,
        adapter_tensor_sha256=model_hash,
    )


def run_gpu(args, config, protocol, splits, monitor, manifest_hash):
    import torch
    from transformers import TrainerCallback

    started = time.monotonic()
    deadline = started + args.max_seconds
    resume = getattr(args, "resume_state", None)
    start_step = resume.step if resume else 0
    training_args = SimpleNamespace(
        out=args.out,
        data=args.out / "inputs/train.jsonl",
        model=config["model"],
        revision=config["revision"],
        seed=args.seed,
        steps=args.steps,
        target_completion_tokens=args.steps * 16 * protocol.max_completion_length,
        lr_scheduler_type="constant",
        max_completion_length=protocol.max_completion_length,
        temperature=protocol.temperature,
        top_p=protocol.top_p,
        top_k=protocol.top_k,
    )
    trainer_options = dict(protocol=protocol)
    if resume is not None:
        trainer_options["resume"] = resume
    trainer, tokenizer = build_trainer(training_args, splits["train"], **trainer_options)
    if (
        json.loads((args.out / "run_config.json").read_text())["resolved_revision"]
        != config["revision"]
    ):
        raise RuntimeError("Pinned model revision mismatch")
    initial_hash = (
        resume.identity["adapter_tensor_sha256"] if resume else adapter_digest(trainer.model)
    )
    reports = json.loads((args.out / "evaluation_index.json").read_text()) if resume else {}
    inherited_labels = set(reports)
    inherited_cost = trainer.token_budget.snapshot() if resume else None
    updates = read_rows(args.out / "optimizer_updates.jsonl") if resume else []
    if resume is not None:
        verify_environment(resume, json.loads((args.out / "run_config.json").read_text()))

    def evaluate(label, tasks, condition="clues", scoring_protocol=protocol):
        print(f"Starting {label}; optimizer step {trainer.state.global_step}", flush=True)
        report = evaluate_live(
            trainer,
            tokenizer,
            scoring_protocol,
            tasks,
            args.out / "eval" / label,
            condition=condition,
            deadline=deadline,
        )
        report["dataset_manifest_sha256"] = manifest_hash
        save_json(args.out / "eval" / label / "report.json", report)
        reports[label] = report
        save_json(args.out / "evaluation_index.json", reports)
        return report

    def require_complete(report):
        if report["status"] != "completed":
            raise RuntimeError("Evaluation exhausted the declared runtime; inspect partial reports")

    def checkpoint_identity():
        return identity(
            protocol,
            manifest_hash,
            config["model"],
            config["revision"],
            adapter_digest(trainer.model),
        )

    if args.prompt_check:
        tasks = monitor[:4]
        arms = {}
        for label, arm in prompt_arms(protocol).items():
            report = evaluate(label, tasks, scoring_protocol=arm)
            rows = read_rows(args.out / "eval" / label / "samples.jsonl")
            arms[label] = dict(
                report=report,
                diagnostics=prompt_diagnostics(rows, protocol),
            )
        complete = all(arm["report"]["status"] == "completed" for arm in arms.values())
        baseline, revised = (arm["diagnostics"] for arm in arms.values())
        differences = (
            {
                key: revised["strict_correct_per_puzzle"][key] - count
                for key, count in baseline["strict_correct_per_puzzle"].items()
            }
            if complete
            else None
        )
        summary = dict(
            status="completed" if complete else "incomplete",
            mode="prompt-check",
            optimizer_updates=trainer.state.global_step,
            final_tests_scored=False,
            arms=arms,
            native_minus_explicit_correct_per_puzzle=differences,
        )
        save_json(args.out / "summary.json", summary)
        lines = [
            "# Paired answer-format check",
            "",
            f"Status: {summary['status']}. Optimizer updates: {summary['optimizer_updates']}.",
            "",
            "| Prompt | Strict correct | Duplicate closes | Correct rejected for duplicates | "
            "Cap hits | Mixed groups (with a valid wrong answer) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, arm in arms.items():
            d = arm["diagnostics"]
            lines.append(
                f"| {label} | {d['strict_correct']}/{d['completions']} | "
                f"{d['repeated_thinking_closes']} | {d['correct_with_redundant_close']} | "
                f"{d['cap_hits']} | {d['mixed_reward_groups']} "
                f"({d['mixed_groups_with_valid_wrong_answer']}) |"
            )
        (args.out / "report.md").write_text(
            "\n".join(lines) + "\n\nDiagnostic repairs never change official scores. "
            "Four paired development puzzles give descriptive results.\n"
        )
        return summary

    if args.final_test:
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

        saved_identity = json.loads((args.adapter / "pilot_identity.json").read_text())
        for key, value in checkpoint_identity().items():
            if key != "adapter_tensor_sha256" and saved_identity.get(key) != value:
                raise ValueError(f"Adapter identity mismatch: {key}")
        base = evaluate("test-base", splits["test"])
        require_complete(base)
        weights = load_peft_weights(str(args.adapter), device=str(trainer.accelerator.device))
        result = set_peft_model_state_dict(trainer.model, weights)
        if (
            result.unexpected_keys
            or adapter_digest(trainer.model) != saved_identity["adapter_tensor_sha256"]
        ):
            raise ValueError("Loaded adapter weights do not match the saved pilot identity")
        final = evaluate("test-adapter", splits["test"])
        require_complete(final)
        selection = getattr(args, "final_test_selection", None)
        base["evaluated_training_step"] = 0
        final["evaluated_training_step"] = (
            selection["specification"]["checkpoint_step"] if selection else None
        )
        for label, report in reports.items():
            save_json(args.out / "eval" / label / "report.json", report)
        save_json(args.out / "evaluation_index.json", reports)
        if trainer.state.global_step != 0 or trainer.token_budget.snapshot()["sampled_completions"]:
            raise RuntimeError("Final-test evaluation performed training work")
        summary = dict(
            status="completed",
            mode="final-test",
            optimizer_updates=0,
            final_tests_scored=True,
            selection=selection,
            protocol_sha256=protocol.sha256,
            dataset_manifest_sha256=manifest_hash,
            elapsed_seconds=time.monotonic() - started,
            sampled_evaluation_tokens=sum(
                report["metrics"]["completion_tokens"] for report in reports.values()
            ),
            comparison=compare_reports(base, final),
            evaluations=reports,
        )
        save_json(args.out / "summary.json", summary)
        write_final_test_report(args.out, summary)
        return summary

    selected = monitor[:4] if args.preflight else splits["dev"]
    control_tasks = selected if args.preflight else monitor
    base = reports["baseline"] if resume else evaluate("baseline", selected)
    require_complete(base)
    control = (
        reports["unchanged-control"] if resume else evaluate("unchanged-control", control_tasks)
    )
    require_complete(control)
    # Subset the full baseline without regenerating it. Per-prompt seeds and
    # fixed prompt-local batching make this a valid repeat comparison.
    ids = {t.id for t in control_tasks}
    baseline_rows = [
        r for r in read_rows(args.out / "eval/baseline/samples.jsonl") if r["task_id"] in ids
    ]
    control_rows = read_rows(args.out / "eval/unchanged-control/samples.jsonl")
    subset_report = dict(
        base, task_ids=[t.id for t in control_tasks], metrics=metrics(baseline_rows)
    )
    structures = {r["structure_id"] for r in baseline_rows}
    subset_report["per_structure"] = {
        s: metrics([r for r in baseline_rows if r["structure_id"] == s]) for s in structures
    }
    control_result = unchanged_control(subset_report, control, baseline_rows, control_rows)
    save_json(args.out / "unchanged_control.json", control_result)
    if not args.preflight and resume is None:
        require_complete(evaluate("baseline-no-clues", monitor, "no_clues"))

    class PilotCallback(TrainerCallback):
        def on_train_begin(self, trainer_args, state, control, **kwargs):
            if resume is not None:
                verify_restored_trainer(trainer, resume, args.out)

        def on_step_end(self, trainer_args, state, control, **kwargs):
            model_hash = adapter_digest(trainer.model)
            update = dict(
                step=state.global_step,
                adapter_tensor_sha256=model_hash,
                differs_from_initial=model_hash != initial_hash,
                differs_from_previous=model_hash
                != (updates[-1]["adapter_tensor_sha256"] if updates else initial_hash),
                elapsed_seconds=time.monotonic() - started,
                training_cost=trainer.token_budget.snapshot(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            updates.append(update)
            with (args.out / "optimizer_updates.jsonl").open("a") as stream:
                stream.write(json.dumps(update) + "\n")
            save_json(args.out / "progress.json", update)
            print(f"Completed optimizer update {state.global_step}/{args.steps}", flush=True)
            if (
                not args.preflight
                and state.global_step in config["evaluation_steps"]
                and state.global_step < args.steps
            ):
                control.should_save = True
                report = evaluate(f"step-{state.global_step}", monitor)
                if report["status"] != "completed":
                    control.should_training_stop = True
            if time.monotonic() >= deadline:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_save(self, trainer_args, state, control, **kwargs):
            folder = args.out / f"checkpoint-{state.global_step}"
            save_json(folder / "pilot_identity.json", checkpoint_identity())

    trainer.add_callback(PilotCallback())
    if time.monotonic() >= deadline:
        raise RuntimeError(
            "No runtime remains after baseline/control evaluations; no training started"
        )
    print(f"Starting actual GRPO training: updates {start_step + 1}–{args.steps}", flush=True)
    train_started = time.monotonic()
    try:
        if resume is None:
            trainer.train()
        else:
            trainer.train(resume_from_checkpoint=str(args.out / "resume_checkpoint"))
    except BaseException:
        # Generated but unconsumed responses still count as incurred training cost.
        save_json(args.out / "partial_training_cost.json", trainer.token_budget.snapshot())
        raise
    training_elapsed = time.monotonic() - train_started
    folder = args.out / "adapter"
    trainer.save_model(str(folder))
    tokenizer.save_pretrained(str(folder))
    trainer.save_state()
    final_identity = checkpoint_identity()
    save_json(folder / "pilot_identity.json", final_identity)
    final = evaluate("final", selected)
    if not args.preflight:
        evaluate("final-no-clues", monitor, "no_clues")
    rows = read_rows(args.out / "rollouts.jsonl")
    audited = summarize_rollouts(rows)
    cost = trainer.token_budget.final_summary()
    if cost["sampled_completion_tokens"] != audited["sampled_completion_tokens"]:
        raise RuntimeError("Training token ledger and rollout journal disagree")
    changed = final_identity["adapter_tensor_sha256"] != initial_hash
    optimizer_entries = len(trainer.optimizer.state)
    step_complete = trainer.state.global_step == args.steps
    eval_complete = all(r["status"] == "completed" for r in reports.values())
    effective = changed and optimizer_entries > 0 and trainer.state.global_step > 0
    summary = dict(
        status="completed" if step_complete and eval_complete and effective else "incomplete",
        mode="preflight" if args.preflight else "train",
        final_tests_scored=False,
        protocol=asdict(protocol),
        protocol_sha256=protocol.sha256,
        dataset_manifest_sha256=manifest_hash,
        requested_optimizer_updates=args.steps,
        optimizer_updates=trainer.state.global_step,
        start_optimizer_step=start_step,
        new_optimizer_updates=trainer.state.global_step - start_step,
        resume=resume.metadata() if resume else None,
        adapter_changed=changed,
        optimizer_state_entries=optimizer_entries,
        mechanics_verified=effective,
        updates_with_adapter_change=sum(u["differs_from_previous"] for u in updates),
        has_correctness_advantages=audited["nonzero_advantages"] > 0,
        training_cost=cost,
        training_rollouts=audited,
        training_diagnostics=metrics(rows),
        task_exposures={
            t.id: sum(r["task_id"] == t.id for r in rows) // 4 for t in splits["train"]
        },
        training_elapsed_seconds_including_intermediate_evaluation=training_elapsed,
        training_elapsed_seconds_excluding_evaluation=training_elapsed
        - sum(
            report["elapsed_seconds"]
            for label, report in reports.items()
            if label.startswith("step-") and label not in inherited_labels
        ),
        elapsed_seconds=time.monotonic() - started,
        sampled_evaluation_tokens=sum(
            r["metrics"].get("completion_tokens", 0)
            for label, r in reports.items()
            if label not in inherited_labels
        ),
        inherited_evaluation_tokens=sum(
            reports[label]["metrics"].get("completion_tokens", 0) for label in inherited_labels
        ),
        new_training_cost={
            key: cost[key] - inherited_cost[key]
            for key in (
                "sampled_completion_tokens",
                "optimizer_completion_tokens",
                "sampled_completions",
            )
        }
        if inherited_cost
        else cost,
        comparison=compare_reports(base, final),
        unchanged_control=control_result,
        evaluations=reports,
        intermediate_comparisons={
            label: compare_reports(subset_report, report)
            for label, report in reports.items()
            if label.startswith("step-")
        },
        log_history=trainer.state.log_history,
        note="No automatic learning pass/fail threshold. Step/token/time limits and actual "
        "update efficacy are reported separately. No-update variability and format gains "
        "must be considered before attributing gains to reasoning. Final test not scored.",
    )
    if args.preflight:
        updates_time = training_elapsed / max(1, trainer.state.global_step)
        eval_time = sum(r["elapsed_seconds"] for r in reports.values()) / max(
            1, sum(r["metrics"]["completions"] for r in reports.values())
        )
        planned_steps = config.get("optimizer_updates", args.steps)
        planned_evaluations = protocol.evaluation_samples * (
            2 * len(splits["dev"]) + (3 + len(config["evaluation_steps"])) * len(monitor)
        )
        summary["planning_estimate"] = dict(
            optimizer_updates=planned_steps,
            training_seconds=updates_time * planned_steps,
            evaluation_completions=planned_evaluations,
            evaluation_seconds=eval_time * planned_evaluations,
            note="One-update extrapolation only; later lengths, backward compute "
            "and memory may vary. "
            "Choose declared time and update limits before the main submission.",
        )
    else:
        final_rows = [
            r for r in read_rows(args.out / "eval/final/samples.jsonl") if r["task_id"] in ids
        ]
        final_monitor = metrics(final_rows)
        baseline_no_clues = reports["baseline-no-clues"]["metrics"]
        final_no_clues = reports["final-no-clues"]["metrics"]
        summary["monitoring_clue_controls"] = dict(
            baseline_clues=subset_report["metrics"],
            baseline_no_clues=baseline_no_clues,
            final_clues=final_monitor,
            final_no_clues=final_no_clues,
            baseline_clue_advantage=(
                subset_report["metrics"].get("correct_and_valid_rate", 0)
                - baseline_no_clues.get("correct_and_valid_rate", 0)
            ),
            final_clue_advantage=(
                final_monitor.get("correct_and_valid_rate", 0)
                - final_no_clues.get("correct_and_valid_rate", 0)
            )
            if len(final_rows) == len(control_tasks) * protocol.evaluation_samples
            and reports["final-no-clues"]["status"] == "completed"
            else None,
        )
    save_json(args.out / "summary.json", summary)
    lines = [
        f"# Ordinary GRPO {summary['mode']}",
        "",
        f"Status: {summary['status']}. Protocol: {protocol.version}.",
        "",
        f"Optimizer updates: {trainer.state.global_step}/{args.steps}. Adapter changed: {changed}.",
        "",
        "| Evaluation | Step | Final accuracy | Answer parseable | Strict format | Cap hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, report in reports.items():
        values = report["metrics"]
        rates = " | ".join(
            f"{values[key]:.1%}" if key in values else "pending"
            for key in (
                "final_answer_accuracy",
                "answer_parseable_rate",
                "format_valid_rate",
                "token_limit_rate",
            )
        )
        lines.append(f"| {label} | {report['checkpoint_step']} | {rates} |")
    evaluation_note = (
        "Preflight evaluations use four fixed dev puzzles. "
        if args.preflight
        else "Baseline/final use full dev; intermediate checks and controls "
        "use the monitoring subset. "
    )
    (args.out / "report.md").write_text(
        "\n".join(lines)
        + "\n\n"
        + evaluation_note
        + "Summary.json contains paired comparisons on matching puzzles, "
        "raw evaluation metrics and training/evaluation costs.\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--prompt-check", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--final-test", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, choices=(44, 45), default=44)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--final-test-spec", type=Path)
    parser.add_argument("--resume-from", type=Path, help="Completed optimizer-boundary checkpoint")
    args = parser.parse_args()
    if args.config is None:
        version = "v2" if args.prompt_check else "v3"
        args.config = ROOT / f"configs/solver-pilot-{version}.json"
    config = json.loads(args.config.read_text())
    protocol_type = (
        LearningProtocol if config["protocol"]["version"] == "solver-pilot-v3" else SolverProtocol
    )
    protocol = protocol_type(**config["protocol"])
    if args.final_test_spec and protocol.version != "solver-pilot-v3":
        parser.error("The frozen final-test selection requires the v3 protocol")
    if args.prompt_check and protocol.version != "solver-pilot-v2":
        parser.error("The historical prompt comparison uses --config configs/solver-pilot-v2.json")
    if args.data_root is None:
        args.data_root = ROOT / "data" / protocol.version
    if config["model"] != "Qwen/Qwen3-1.7B" or config["revision"] != MODEL_REVISION:
        parser.error("Use the pinned model for this pilot")
    declared_steps = config["optimizer_updates"]
    if config["lr_scheduler_type"] != "constant" or declared_steps < 1:
        parser.error("Use a declared constant-LR pilot with a positive total update count")
    if (
        config["max_training_completion_tokens"]
        != declared_steps * 16 * protocol.max_completion_length
    ):
        parser.error("Declared token safety ceiling must match the frozen update/batch/cap limit")
    if config["evaluation_steps"] != sorted(set(config["evaluation_steps"])) or any(
        not 0 < step < declared_steps for step in config["evaluation_steps"]
    ):
        parser.error("Intermediate evaluation steps must be ordered within the declared run")
    if args.final_test != (args.adapter is not None):
        parser.error("--adapter is required only for explicit --final-test")
    if args.resume_from and not args.train:
        parser.error("--resume-from applies to --train")
    if args.final_test_spec and not args.final_test:
        parser.error("--final-test-spec applies to --final-test")
    if args.out.exists():
        parser.error("Use a fresh output directory; --resume-from reads an existing checkpoint")
    if args.max_seconds is None:
        if not (args.preflight or args.prompt_check or args.prepare_only):
            parser.error("Set --max-seconds after reviewing preflight timings")
        args.max_seconds = 6300 if args.prompt_check else 5400
    if args.max_seconds < 1:
        parser.error("Positive walltime budget required")
    if args.prompt_check and args.steps is not None:
        parser.error("The prompt check has zero optimizer updates; omit --steps")
    args.steps = (
        (1 if args.preflight or args.prompt_check else config["optimizer_updates"])
        if args.steps is None
        else args.steps
    )
    if not 1 <= args.steps <= declared_steps or args.preflight and args.steps != 1:
        parser.error(f"Preflight uses one update; this config allows 1–{declared_steps} updates")
    splits, monitor, manifest = prepare_data(args.data_root, protocol, config["data_seed"])
    manifest_hash = digest(args.data_root / "manifest.json")
    args.final_test_selection = None
    if args.final_test and protocol.version == "solver-pilot-v3":
        if args.final_test_spec is None:
            args.final_test_spec = ROOT / "configs/solver-final-test-v3.json"
        args.final_test_selection = validate_final_test(
            args.adapter, args.final_test_spec, protocol, config, args.data_root
        )
    args.resume_state = (
        load_resume(args.resume_from, protocol, config, args.data_root, args.seed, args.steps)
        if args.resume_from
        else None
    )
    args.out.mkdir(parents=True)
    inputs = args.out / "inputs"
    inputs.mkdir()
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "manifest.json"):
        shutil.copyfile(args.data_root / name, inputs / name)
    shutil.copyfile(args.config, args.out / "experiment_config.json")
    if args.final_test_selection:
        args.adapter = snapshot_final_test(
            args.adapter, args.final_test_spec, args.final_test_selection, args.out
        )
    if args.resume_state is not None:
        stage_resume(args.resume_state, args.out)
    (args.out / "source_changes.patch").write_text(
        subprocess.check_output(
            ["git", "diff", "HEAD", "--", "src", "scripts", "configs", "uv.lock"], text=True
        )
    )
    mode_name = next(
        name
        for name in ("preflight", "prompt-check", "final-test", "train")
        if getattr(args, name.replace("-", "_"))
    )
    prompt_plan = {}
    if args.prompt_check:
        prompt_plan = dict(
            puzzle_ids=[task.id for task in monitor[:4]],
            arms={
                label: dict(
                    protocol=asdict(arm),
                    protocol_sha256=arm.sha256,
                    prompts={task.id: arm.prompt(task) for task in monitor[:4]},
                )
                for label, arm in prompt_arms(protocol).items()
            },
        )
    save_json(
        args.out / "plan.json",
        dict(
            config=config,
            config_sha256=digest(args.config),
            protocol_sha256=protocol.sha256,
            manifest=manifest,
            dataset_manifest_sha256=manifest_hash,
            seed=args.seed,
            requested_optimizer_updates=0 if args.final_test or args.prompt_check else args.steps,
            max_seconds=args.max_seconds,
            final_test_requested=args.final_test,
            final_test_selection=args.final_test_selection,
            final_tests_scored=False,
            mode=mode_name,
            prompt_check=prompt_plan,
            resume=args.resume_state.metadata() if args.resume_state else None,
            git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            git_status=subprocess.check_output(["git", "status", "--porcelain"], text=True),
            source_sha256={
                str(p.relative_to(ROOT)): digest(p)
                for p in (
                    sorted((ROOT / "src").rglob("*.py"))
                    + sorted((ROOT / "scripts").glob("*.py"))
                    + [
                        ROOT / "scripts/solver_pilot_bouchet.sbatch",
                        ROOT / "scripts/bouchet_setup.sh",
                        ROOT / "uv.lock",
                    ]
                )
            },
            allocator_config=os.environ.get("PYTORCH_ALLOC_CONF"),
            prepare_only=args.prepare_only,
        ),
    )
    if args.prepare_only:
        print(f"Prepared frozen inputs and plan; no model loaded: {args.out}")
        return
    try:
        summary = run_gpu(args, config, protocol, splits, monitor, manifest_hash)
    except BaseException as error:
        save_json(
            args.out / "failure.json",
            dict(status="failed", error=f"{type(error).__name__}: {error}"),
        )
        raise
    print(f"{summary['status']}: {args.out / 'summary.json'}", flush=True)
    if summary["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
