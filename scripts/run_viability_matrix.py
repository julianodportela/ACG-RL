"""Run one stage of the frozen inference matrix; never optimize model weights."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from acg_rl.calibration import make_probe_sampler, restore_calibration_inputs, validate_probe_rows
from acg_rl.curriculum import Benchmarks
from acg_rl.data import digest
from acg_rl.training import build_trainer
from acg_rl.viability import (
    load_matrix,
    matrix_prompt,
    matrix_summary,
    prepare_matrix,
    summarize_arm,
)

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def save_report(out, summary):
    save_json(out / "summary.json", summary)
    lines = [
        "# Model viability inference matrix",
        "",
        f"Status: {summary['status']}",
        "",
        "| Arm | Status | Correct with clues | Without clues | Mixed groups | Format | Cap |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, arm in summary["arms"].items():
        c = arm.get("conditions", {}).get("clues")
        n = arm.get("conditions", {}).get("no_clues")
        if c:
            control = f"{n['accuracy']:.1%}" if n else "pending"
            lines.append(
                f"| {name} | {arm['status']} | {c['correct']}/{c['completions']} "
                f"({c['accuracy']:.1%}) | {control} | {c['mixed_group_rate']:.1%} "
                f"| {c['format_valid_rate']:.1%} | {c['token_limit_rate']:.1%} |"
            )
        else:
            lines.append(f"| {name} | {arm['status']} | pending | pending | — | — | — |")
    lines += [
        "",
        f"Saved completion tokens (including any referenced stage): "
        f"{summary['sampled_completion_tokens']:,}.",
        "Optimizer updates: 0. Uniform legal guessing: 11.1%.",
        "",
        summary["interpretation"],
        "",
        "See summary.json for paired differences, output-code frequencies, per-secret,",
        "per-puzzle, per-structure and feedback-pattern results. Missing controls remain",
        "pending. Failed generation may incur unjournaled GPU work; consult logs and",
        "Slurm accounting. No confirmation, RL or stronger-model job is launched here.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def run_arm(tasks, arm, sampler, out, *, max_seconds, max_tokens, diagnostics=None):
    started = time.monotonic()
    rows, status, reason = [], "incomplete", None

    def save():
        summary = summarize_arm(rows, tasks)
        summary.update(
            arm=arm,
            status=status,
            stop_reason=reason,
            elapsed_seconds=time.monotonic() - started,
            max_seconds=max_seconds,
            max_sampled_tokens=max_tokens,
            budget_overshoot_tokens=max(0, sum(r["output_tokens"] for r in rows) - max_tokens),
        )
        save_json(out / "summary.json", summary)
        return summary

    save()
    try:
        for condition in ("clues", "no_clues"):
            for start in range(0, len(tasks), 4):
                if time.monotonic() - started >= max_seconds:
                    reason = "time_limit"
                    return save()
                if sum(r["output_tokens"] for r in rows) >= max_tokens:
                    reason = "sampled_token_limit"
                    return save()
                batch = tasks[start : start + 4]
                generated = sampler(batch, condition)
                records = [dict(r, condition=condition, arm=arm["id"]) for r in generated]
                # Preserve and charge even invalid batches before checking their contents.
                with (out / "samples.jsonl").open("a") as stream:
                    for row in records:
                        stream.write(json.dumps(row) + "\n")
                previous = {r["group_id"] for r in rows}
                rows.extend(records)
                validate_probe_rows(generated, batch, arm["max_completion_length"])
                if previous & {r["group_id"] for r in generated}:
                    raise ValueError("Sampler reused a prompt-group identity")
                if diagnostics:
                    diagnostics()
                save()
                print(
                    f"{arm['id']} {condition}: {min(start + 4, len(tasks))}/{len(tasks)}",
                    flush=True,
                )
        status, reason = "completed", "planned_probes_complete"
        return save()
    except BaseException as error:
        status, reason = "failed", f"{type(error).__name__}: {error}"
        try:
            save()
        except (ValueError, KeyError):
            save_json(
                out / "summary.json",
                dict(
                    status=status,
                    stop_reason=reason,
                    complete=False,
                    completions=len(rows),
                    sampled_completion_tokens=sum(r["output_tokens"] for r in rows),
                    optimizer_updates=0,
                ),
            )
        raise


def execute_arm(plan, arm, out, max_seconds, max_tokens, reference_metadata):
    import torch

    from acg_rl.tasks import Task

    tasks = [Task.from_dict(row) for row in plan["tasks"]]
    args = SimpleNamespace(
        out=out,
        data=out.parent / "tasks.jsonl",
        model=plan["model"]["id"],
        revision=plan["model"]["revision"],
        seed=plan["seed"],
        steps=20,  # Audit configuration only; train() is never called.
        target_completion_tokens=None,
        lr_scheduler_type="linear",
        **{key: arm[key] for key in ("temperature", "top_p", "top_k", "max_completion_length")},
    )
    trainer, tokenizer = build_trainer(args, tasks)

    def adapter_digest():
        checksum = hashlib.sha256()
        for name, parameter in sorted(trainer.model.named_parameters()):
            if parameter.requires_grad:
                checksum.update(name.encode())
                checksum.update(
                    parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                )
        return checksum.hexdigest()

    initial_adapter = adapter_digest()
    metadata = json.loads((out / "run_config.json").read_text())
    if metadata["resolved_revision"] != args.revision:
        raise RuntimeError("Pinned model revision mismatch")
    if reference_metadata:
        for key in ("gpu", "packages", "python"):
            if metadata[key] != reference_metadata[key]:
                raise RuntimeError(f"Unmatched execution environment: {key}")
        if initial_adapter != reference_metadata["initial_adapter_sha256"]:
            raise RuntimeError("Initial adapter weights differ between matrix arms")
    metadata.update(
        experiment="model-viability-no-updates",
        prompt_version=arm["prompt"],
        enable_thinking=arm["enable_thinking"],
        arm=arm,
        initial_adapter_sha256=initial_adapter,
        git_status=subprocess.check_output(["git", "status", "--porcelain"], text=True),
    )
    # Check exact rendered input lengths before allowing GRPO's left truncation.
    rendered = []
    for condition in ("clues", "no_clues"):
        for task in tasks:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": matrix_prompt(task, condition, arm["prompt"])}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=arm["enable_thinking"],
            )
            length = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            if length > trainer.args.max_prompt_length:
                raise RuntimeError("Matrix prompt would be truncated")
            rendered.append(
                dict(task_id=task.id, condition=condition, prompt=prompt, tokens=length)
            )
    save_json(out / "rendered_prompts.json", rendered)
    save_json(out / "run_config.json", metadata)
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    if arm["enable_thinking"] and (close_id is None or close_id == tokenizer.unk_token_id):
        raise RuntimeError("Tokenizer does not identify the thinking close token")
    base_sampler = make_probe_sampler(
        trainer,
        tokenizer,
        out,
        prompt_builder=lambda t, c: matrix_prompt(t, c, arm["prompt"]),
        enable_thinking=arm["enable_thinking"],
    )

    def sampler(batch, condition):
        rows = base_sampler(batch, condition)
        for row in rows:
            ids = row["completion_ids"]
            thinking = arm["enable_thinking"]
            closed = close_id in ids if thinking else None
            row.update(
                thinking_closed=closed,
                reasoning_tokens=(ids.index(close_id) if closed else len(ids))
                if thinking
                else None,
            )
        return rows

    def diagnostics():
        save_json(
            out / "memory_profile.json",
            dict(
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                note="First full generation batch is the memory probe; peaks updated each batch.",
            ),
        )
        if trainer.state.global_step or trainer.token_budget.optimizer_steps:
            raise RuntimeError("Inference matrix must never update weights")

    trainer.model.train()  # Same audited path as prior calibration; dropout is disabled.
    torch.cuda.reset_peak_memory_stats()
    try:
        summary = run_arm(
            tasks,
            arm,
            sampler,
            out,
            max_seconds=max_seconds,
            max_tokens=max_tokens,
            diagnostics=diagnostics,
        )
    finally:
        diagnostics()
    final_adapter = adapter_digest()
    metadata["final_adapter_sha256"] = final_adapter
    save_json(out / "run_config.json", metadata)
    if final_adapter != initial_adapter:
        raise RuntimeError("Inference matrix changed adapter weights")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--reference", type=Path, help="Completed stage-1 output; required for stage 2"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=12600)
    parser.add_argument("--max-sampled-tokens", type=int)
    parser.add_argument("--internal-arm", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.internal_arm:
        plan = json.loads((args.out.parent / "plan.json").read_text())
        arm = next(a for a in plan["arms"] if a["id"] == args.internal_arm)
        reference = json.loads(args.reference.read_text()) if args.reference else None
        try:
            summary = execute_arm(
                plan, arm, args.out, args.max_seconds, args.max_sampled_tokens, reference
            )
        except BaseException as error:
            save_json(args.out / "failure.json", dict(error=f"{type(error).__name__}: {error}"))
            raise
        raise SystemExit(0 if summary["status"] == "completed" else 2)
    if args.out.exists() or not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("Use a fresh output directory and positive limits")
    if args.stage == 1 and args.reference or args.stage == 2 and not args.reference:
        parser.error("Stage 1 takes no reference; stage 2 requires --reference STAGE1_OUT")
    matrix_path = ROOT / "configs/viability-matrix-v1.json"
    matrix = load_matrix(matrix_path)
    source_hashes = {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve(), ROOT / "uv.lock"]
    }
    benchmarks_path = ROOT / "data/calibration-v1"
    bundle = ROOT / "results/calibration-2026-10-18"
    restore_calibration_inputs(
        benchmarks_path, bundle / "artifacts.tar.gz", bundle / "inventory.json"
    )
    tasks, plan = prepare_matrix(matrix, Benchmarks.load(benchmarks_path), args.stage)
    limit = (
        plan["budget"]["proposed_sampled_token_ceiling"]
        if args.max_sampled_tokens is None
        else args.max_sampled_tokens
    )
    if limit < 1:
        parser.error("Sampled token limit must be positive")
    summaries, reference_metadata = {}, None
    if args.reference:
        previous_plan = json.loads((args.reference / "plan.json").read_text())
        previous = json.loads((args.reference / "summary.json").read_text())
        if (
            previous_plan["stage"] != 1
            or previous["status"] != "completed"
            or previous_plan["matrix_sha256"] != digest(matrix_path)
            or previous_plan["source_sha256"] != source_hashes
            or json.dumps(previous_plan["tasks"], sort_keys=True)
            != json.dumps(plan["tasks"], sort_keys=True)
        ):
            parser.error(
                "Reference must be a completed stage 1 of this exact matrix and puzzle set"
            )
        summaries.update(previous["arms"])
        reference_metadata = json.loads((args.reference / "A0/run_config.json").read_text())
    args.out.mkdir(parents=True)
    plan.update(
        matrix_sha256=digest(matrix_path),
        source_sha256=source_hashes,
        job_id=os.environ.get("SLURM_JOB_ID"),
        max_seconds=args.max_seconds,
        max_sampled_tokens=limit,
        reference=str(args.reference.resolve()) if args.reference else None,
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        git_status=subprocess.check_output(["git", "status", "--porcelain"], text=True),
    )
    save_json(args.out / "plan.json", plan)
    save_json(args.out / "matrix.json", matrix)
    if args.reference:
        save_json(args.out / "reference_summary.json", previous)
    (args.out / "tasks.jsonl").write_text(
        "".join(json.dumps(dict(split="calibration", **t.to_dict())) + "\n" for t in tasks)
    )
    if args.prepare_only:
        print(f"Prepared stage {args.stage}, {len(tasks)} puzzles; no model loaded: {args.out}")
        return
    started = time.monotonic()
    status, stop_reason = "incomplete", None

    def save():
        summary = matrix_summary(plan, summaries)
        summary.update(
            status=status,
            stop_reason=stop_reason,
            stage=args.stage,
            elapsed_seconds=time.monotonic() - started,
            stage_sampled_completion_tokens=sum(
                summaries.get(a["id"], {}).get("sampled_completion_tokens", 0) for a in plan["arms"]
            ),
        )
        save_report(args.out, summary)
        return summary

    save()
    for arm in plan["arms"]:
        spent = save()["stage_sampled_completion_tokens"]
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 0 or spent >= limit:
            stop_reason = "stage_budget_limit"
            break
        out = args.out / arm["id"]
        out.mkdir()
        reference_path = args.out / "environment_reference.json"
        if reference_metadata:
            save_json(reference_path, reference_metadata)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--out",
            str(out.resolve()),
            "--internal-arm",
            arm["id"],
            "--max-seconds",
            str(remaining),
            "--max-sampled-tokens",
            str(limit - spent),
        ]
        if reference_metadata:
            command += ["--reference", str(reference_path.resolve())]
        print(f"Starting {arm['id']} in a fresh process", flush=True)
        try:
            with (out / "process.log").open("w") as log:
                result = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, timeout=remaining
                )
            exit_code = result.returncode
        except subprocess.TimeoutExpired:
            exit_code = 124
        summary_path = out / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        # A killed child may have newer journal records than its last summary.
        journal = out / "rollouts.jsonl"
        journal_tokens = 0
        if journal.exists():
            for line in journal.read_text().splitlines():
                try:
                    journal_tokens += json.loads(line)["output_tokens"]
                except (json.JSONDecodeError, KeyError):
                    continue  # Termination can leave one partial final record.
        summary["journaled_completion_tokens"] = journal_tokens
        summary["sampled_completion_tokens"] = max(
            summary.get("sampled_completion_tokens", 0), journal_tokens
        )
        summary.setdefault("complete", False)
        if exit_code or not summary.get("complete"):
            summary.update(status="failed" if exit_code != 2 else "incomplete", exit_code=exit_code)
        summaries[arm["id"]] = summary
        if exit_code or not summary.get("complete"):
            status, stop_reason = summary["status"], f"{arm['id']} stopped; inspect its process.log"
            save()
            break
        if reference_metadata is None:
            reference_metadata = json.loads((out / "run_config.json").read_text())
        save()
    else:
        status, stop_reason = "completed", "planned_stage_complete"
    save()
    print(f"{status}: {args.out / 'report.md'}", flush=True)
    if status != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
