"""Run GPU validation, require its audit, then run the frozen uniform/joint pilot."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from audit_curriculum_run import audit, read, require
from prepare_joint_comparison import prepare

from acg_rl.evaluation import learning_value, save_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--benchmarks", type=Path, default=Path("data/calibration-v1"))
    p.add_argument("--smoke-benchmarks", type=Path, default=Path("data/curriculum-smoke14"))
    p.add_argument("--seconds", type=int, default=28000)
    p.add_argument("--validation-only", action="store_true")
    p.add_argument(
        "--validated-run", type=Path, help="Reuse an independently audited GPU validation"
    )
    args = p.parse_args()
    require(bool(os.environ.get("SLURM_JOB_ID")), "Run only within a GPU allocation")
    require(
        not subprocess.check_output(["git", "status", "--porcelain"], text=True).strip(),
        "Commit before running",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = dict(
        status="running",
        job_id=os.environ["SLURM_JOB_ID"],
        stages=[],
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        allocated_gpu_seconds_ceiling=3600 if args.validation_only else 28800,
        execution_seconds_limit=args.seconds,
        final_tests_scored=False,
    )

    def save():
        (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def stage(name, command):
        remaining = args.seconds - (time.monotonic() - start)
        require(remaining > 60, "No execution time remains")
        record = dict(name=name, command=command, started_at_unix=time.time())
        manifest["stages"].append(record)
        save()
        print(f"Starting {name}", flush=True)
        began = time.monotonic()
        with (args.out / f"{name}.log").open("w") as log:
            process = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=remaining, check=False
            )
        record.update(exit_code=process.returncode, elapsed_seconds=time.monotonic() - began)
        save()
        require(process.returncode == 0, f"Stage failed: {name}")
        return record["elapsed_seconds"]

    def validate(name, benchmarks, blocks, budget):
        report = audit(args.out / name, benchmarks, blocks, budget)
        save_report(report, args.out / name / "independent_audit.json")
        print(f"Audit passed: {name}", flush=True)

    try:
        if args.validated_run:
            require(
                not args.validation_only, "Cannot combine validation-only and reused validation"
            )
            report = audit(args.validated_run, args.smoke_benchmarks, 2, False)
            old_commit = report["source_commit"]
            # Reusing validation is allowed only if all training/feedback code is identical.
            for path in (
                "scripts/train_curriculum.py",
                "src/acg_rl/curriculum.py",
                "src/acg_rl/training.py",
                "src/acg_rl/evaluation.py",
                "src/acg_rl/selectors.py",
                "src/acg_rl/tasks.py",
                "src/acg_rl/data.py",
                "src/acg_rl/budget.py",
                "pyproject.toml",
                "uv.lock",
            ):
                previous = subprocess.check_output(["git", "show", f"{old_commit}:{path}"])
                require(previous == Path(path).read_bytes(), f"Validation code changed: {path}")
            manifest["reused_validation"] = dict(
                path=str(args.validated_run.resolve()), audit=report
            )
        else:
            stage(
                "validation",
                [
                    sys.executable,
                    "scripts/train_curriculum.py",
                    "--benchmarks",
                    str(args.smoke_benchmarks),
                    "--out",
                    str(args.out / "validation"),
                    "--strategy",
                    "joint",
                    "--data-mode",
                    "fixed-pool",
                    "--steps",
                    "2",
                    "--steps-per-block",
                    "1",
                    "--target-completion-tokens",
                    "100000",
                ],
            )
            validate("validation", args.smoke_benchmarks, 2, False)
        manifest["gpu_validation_passed"] = True
        save()
        if args.validation_only:
            manifest["status"] = "validation_completed"
            return
        plan = prepare(args.benchmarks, args.out)
        save_report(plan, args.out / "comparison_plan.json")
        first_seconds = None
        for arm in plan["arms"]:
            if first_seconds is not None:
                require(
                    args.seconds - (time.monotonic() - start) > first_seconds * 1.15 + 300,
                    "Insufficient remaining time for the second arm; preserve partial result",
                )
            command = [sys.executable, *arm["command"][1:]]
            elapsed = stage(arm["strategy"], command)
            validate(arm["strategy"], args.benchmarks, 3, True)
            first_seconds = elapsed
        reports, configs, summaries = {}, {}, {}
        for name in ("uniform", "joint"):
            events = [read(path) for path in sorted((args.out / name / "blocks").glob("*.json"))]
            reports[name] = (events[0]["before_report"], events[-1]["after_report"])
            configs[name] = read(args.out / name / "curriculum_config.json")
            summaries[name] = read(args.out / name / "curriculum_summary.json")
        require(
            configs["uniform"]["protocol"] == configs["joint"]["protocol"], "Arm protocol drift"
        )
        require(
            reports["uniform"][0]["results"] == reports["joint"][0]["results"],
            "Fresh-arm baselines differ",
        )
        tokens = [summaries[name]["sampled_completion_tokens"] for name in ("uniform", "joint")]
        comparison = dict(
            arms={
                name: learning_value(*reports[name], summaries[name]["sampled_completion_tokens"])
                for name in ("uniform", "joint")
            },
            joint_minus_uniform=learning_value(reports["uniform"][1], reports["joint"][1], 1),
            actual_training_tokens=dict(zip(("uniform", "joint"), tokens, strict=True)),
            relative_token_difference=abs(tokens[0] - tokens[1]) / max(tokens),
            budget_matched=abs(tokens[0] - tokens[1]) / max(tokens) <= 0.05,
            note="One-seed three-block exploratory comparison. Development was used as feedback; "
            "this is not an independent final-test estimate. No training-seed uncertainty.",
        )
        # Cross-arm difference has no training-token denominator of its own.
        for key in ("gain_per_1k_training_tokens", "training_tokens"):
            comparison["joint_minus_uniform"].pop(key)
        save_report(comparison, args.out / "comparison.json")
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save()


if __name__ == "__main__":
    main()
