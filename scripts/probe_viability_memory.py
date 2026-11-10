"""Test the original first A6 batch with expandable CUDA allocation; no matrix continuation."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from acg_rl.data import digest

ROOT = Path(__file__).resolve().parents[1]
ALLOCATOR = "backend:native,expandable_segments:True"


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def child_probe(out, reference, max_seconds):
    import run_viability_matrix as runner
    import torch

    plan = json.loads((out.parent / "plan.json").read_text())
    arm = next(a for a in plan["arms"] if a["id"] == "A6")
    metadata = json.loads((reference / "A0/run_config.json").read_text())
    original_run_arm = runner.run_arm
    started = time.monotonic()

    def snapshot(phase):
        stats = torch.cuda.memory_stats()
        free, total = torch.cuda.mem_get_info()
        record = dict(
            phase=phase,
            elapsed_seconds=time.monotonic() - started,
            allocator_backend=torch.cuda.memory.get_allocator_backend(),
            allocator_config=os.environ["PYTORCH_ALLOC_CONF"],
            allocated_bytes=torch.cuda.memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            inactive_split_bytes=stats.get("inactive_split_bytes.all.current"),
            allocation_retries=stats.get("num_alloc_retries"),
            allocator_oom_count=stats.get("num_ooms"),
            device_free_bytes=free,
            device_total_bytes=total,
        )
        with (out / "allocator_snapshots.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def instrumented_run(tasks, arm, sampler, arm_out, **kwargs):
        def observed_sampler(batch, condition):
            snapshot("before_generation_and_scoring")
            try:
                return sampler(batch, condition)
            finally:
                snapshot("after_generation_and_scoring")

        return original_run_arm(tasks, arm, observed_sampler, arm_out, **kwargs)

    runner.run_arm = instrumented_run
    # Retain all 16 dataset tasks and the original 16-response generation batch.
    # The one-token stop target is checked at batch boundaries: it stops after the
    # first complete batch, rather than truncating or changing any completion.
    runner.execute_arm(plan, arm, out, max_seconds, 1, metadata)


def probe_result(out, exit_code, elapsed_seconds):
    arm_out = out / "A6"
    summary_path = arm_out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    rows_path = arm_out / "samples.jsonl"
    rows = []
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    # The child exits zero only after the usual score validation and unchanged
    # adapter checks. Its arm summary is intentionally incomplete (one batch).
    completed = (
        exit_code == 0
        and summary.get("stop_reason") == "sampled_token_limit"
        and len(rows) == 16
        and all(r["condition"] == "clues" for r in rows)
    )
    log = (arm_out / "process.log").read_text()
    return dict(
        status="completed_one_batch" if completed else "failed_or_timed_out",
        exit_code=exit_code,
        elapsed_seconds=elapsed_seconds,
        recorded_completions=len(rows),
        recorded_completion_tokens=sum(r["output_tokens"] for r in rows),
        completion_cap_exercised=any(r["token_limit_hit"] for r in rows),
        allocation_warning_in_log="memory allocation failed with OOM" in log,
        allocator_support_warning_in_log="expandable_segments not supported" in log,
        optimizer_updates=0,
        note="Diagnostic only, not a completed A6 arm or a trainability result. "
        "One batch cannot guarantee that later batches or native thinking will fit. "
        "Inspect allocator snapshots, warnings and runtime before a full rerun.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--internal-probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.internal_probe:
        child_probe(args.out, args.reference, args.max_seconds)
        return
    if args.out.exists() or args.max_seconds < 1:
        parser.error("Use a fresh output directory and positive time limit")
    # These affect memory management, not shape, dtype, sampling or response count.
    # Set before any child imports torch. Avoid an inherited conflicting alias.
    os.environ["PYTORCH_ALLOC_CONF"] = ALLOCATOR
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_viability_matrix.py"),
            "--stage",
            "2",
            "--reference",
            str(args.reference.resolve()),
            "--out",
            str(args.out.resolve()),
            "--prepare-only",
        ],
        check=True,
        timeout=60,
    )
    config = dict(
        status="prepared",
        experiment="viability-A6-first-batch-allocator-diagnostic",
        allocator_config=ALLOCATOR,
        legacy_allocator_alias_removed=True,
        reference=str(args.reference.resolve()),
        reference_plan_sha256=digest(args.reference / "plan.json"),
        diagnostic_source_sha256=digest(Path(__file__)),
        max_seconds=args.max_seconds,
        expected_completions=16,
        max_completion_length=8192,
        shape_or_sampling_changes=False,
        automatic_matrix_continuation=False,
    )
    save(args.out / "memory_probe_config.json", config)
    if args.prepare_only:
        print(f"Prepared allocator diagnostic; no model loaded: {args.out}")
        return
    arm_out = args.out / "A6"
    arm_out.mkdir()
    config["status"] = "running"
    save(args.out / "memory_probe_config.json", config)
    started = time.monotonic()
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal-probe",
        "--out",
        str(arm_out.resolve()),
        "--reference",
        str(args.reference.resolve()),
        "--max-seconds",
        str(args.max_seconds),
    ]
    try:
        with (arm_out / "process.log").open("w") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=args.max_seconds
            )
        exit_code = result.returncode
    except subprocess.TimeoutExpired:
        exit_code = 124
    result = probe_result(args.out, exit_code, time.monotonic() - started)
    save(args.out / "memory_probe_result.json", result)
    config["status"] = result["status"]
    save(args.out / "memory_probe_config.json", config)
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] != "completed_one_batch":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
