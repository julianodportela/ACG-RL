"""Bounded seed-43 screen: execution controls, token-stop smoke, then two arms."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from acg_rl.comparison import (
    DEV_SHA256,
    MODEL_REVISION,
    TRAIN_SHA256,
    check_protocol,
    prepare_active5,
    summarize_pair,
)
from acg_rl.data import digest
from acg_rl.evaluation import learning_value, save_report


def restore_inputs():
    archive = Path("results/calibration-2026-10-18/artifacts.tar.gz")
    inventory = json.loads(archive.with_name("inventory.json").read_text())
    if digest(archive) != inventory["archive_sha256"]:
        raise RuntimeError("Dataset archive checksum mismatch")
    hashes = {row["path"]: row["sha256"] for row in inventory["files"]}
    with tarfile.open(archive) as stream:
        for name in ("train.jsonl", "hard_dev.jsonl", "hard_dev-smoke14.jsonl", "manifest.json"):
            path = Path("data/calibration-v1") / name
            raw = stream.extractfile(str(path)).read()
            if hashlib.sha256(raw).hexdigest() != hashes[str(path)]:
                raise RuntimeError(f"Dataset member checksum mismatch: {path}")
            if path.exists():
                if path.read_bytes() != raw:
                    raise RuntimeError(f"Existing dataset differs; refusing overwrite: {path}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("Commit the experiment implementation before running")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = dict(
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        job_id=os.environ.get("SLURM_JOB_ID"),
        status="running",
        seed=43,
        arm_order=["all-s43", "active5-s43"],
        target_completion_tokens=400_000,
        max_steps=40,
        lr_scheduler_type="constant",
        workers=args.workers,
        model_revision=MODEL_REVISION,
        prompt_version="original",
        completion_cap=2048,
        smoke_only=args.smoke_only,
        started_at_unix=time.time(),
        stages=[],
    )

    def write_manifest():
        (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def run(name, script, *arguments):
        command = [sys.executable, f"scripts/{script}", *map(str, arguments)]
        record = dict(name=name, command=command, started_at_unix=time.time())
        manifest["stages"].append(record)
        write_manifest()
        print(f"Starting {name}", flush=True)
        stage_start = time.monotonic()
        with (args.out / f"{name}.log").open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        record.update(exit_code=result.returncode, elapsed_seconds=time.monotonic() - stage_start)
        write_manifest()
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect its retained log")

    def evaluate(name, data, *extra):
        run(
            name,
            "evaluate_checkpoint.py",
            "--data",
            data,
            "--out",
            args.out / name,
            "--workers",
            args.workers,
            *extra,
        )

    def train(name, data, target, steps):
        run(
            name,
            "train_grpo.py",
            "--data",
            data,
            "--out",
            args.out / name,
            "--revision",
            MODEL_REVISION,
            "--seed",
            43,
            "--steps",
            steps,
            "--target-completion-tokens",
            target,
            "--lr-scheduler-type",
            "constant",
            "--max-completion-length",
            2048,
        )

    try:
        restore_inputs()
        train_data = Path("data/calibration-v1/train.jsonl")
        dev_data = Path("data/calibration-v1/hard_dev.jsonl")
        if digest(train_data) != TRAIN_SHA256 or digest(dev_data) != DEV_SHA256:
            raise RuntimeError("Frozen dataset identity mismatch")
        subset = prepare_active5(train_data, args.out / "active5-data")
        manifest["dataset"] = {"train": TRAIN_SHA256, "development": DEV_SHA256, "subset": subset}
        write_manifest()
        evaluate("controls", Path("data/calibration-v1/hard_dev-smoke14.jsonl"), "--controls")
        train("budget-smoke", train_data, 1, 2)
        smoke = json.loads((args.out / "budget-smoke/training_summary.json").read_text())
        config = json.loads((args.out / "budget-smoke/run_config.json").read_text())
        if not (
            smoke["optimizer_steps"] == 1
            and smoke["budget_complete"]
            and smoke["stop_reason"] == "token_target"
            and smoke["unused_completion_tokens"] == 0
            and config["grpo_config"]["lr_scheduler_type"] == "constant"
        ):
            raise RuntimeError("Token-stop/schedule GPU smoke validation failed")
        checkpoint = args.out / "budget-smoke/checkpoint-1"
        if not all(
            (checkpoint / name).exists()
            for name in (
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
                "trainer_state.json",
                "cost_state.json",
            )
        ):
            raise RuntimeError("Stopped training did not preserve optimizer/resume state")
        # Also exercises loading an actual saved adapter with the pinned base and
        # disabling it. The smoke adapter is never the initial model for either arm.
        evaluate(
            "saved-adapter-control",
            Path("data/calibration-v1/hard_dev-smoke14.jsonl"),
            "--adapter",
            args.out / "budget-smoke/adapter",
            "--disable-adapter",
        )
        from acg_rl.comparison import compare_control

        saved_control = compare_control(
            json.loads((args.out / "controls/base-first.json").read_text()),
            json.loads((args.out / "saved-adapter-control/original.json").read_text()),
        )
        save_report(saved_control, args.out / "saved-adapter-control-result.json")
        if not saved_control["passed"]:
            raise RuntimeError("Saved-adapter loading control failed")
        if args.smoke_only:
            manifest["status"] = "smoke_passed"
            return
        evaluate("base", dev_data)
        before = json.loads((args.out / "base/original.json").read_text())
        results, after_reports, training_summaries = {}, {}, {}
        for arm, source in (
            ("all-s43", train_data),
            ("active5-s43", args.out / "active5-data/train.jsonl"),
        ):
            train(arm, source, 400_000, 40)
            training = json.loads((args.out / arm / "training_summary.json").read_text())
            evaluate(f"{arm}-after", dev_data, "--adapter", args.out / arm / "adapter")
            after = json.loads((args.out / f"{arm}-after/original.json").read_text())
            if after["metadata"]["checkpoint"]["training_config_sha256"] != digest(
                args.out / arm / "run_config.json"
            ):
                raise RuntimeError("Evaluation checkpoint provenance mismatch")
            results[arm] = summarize_pair(before, after, training)
            after_reports[arm], training_summaries[arm] = after, training
            save_report(results[arm], args.out / f"{arm}-comparison.json")
        check_protocol(after_reports["all-s43"], after_reports["active5-s43"])
        costs = [
            training_summaries[arm]["sampled_completion_tokens"] for arm in manifest["arm_order"]
        ]
        mismatch = (max(costs) - min(costs)) / min(costs)
        difference = learning_value(after_reports["all-s43"], after_reports["active5-s43"], 1)
        summary = dict(
            arms=results,
            seed=43,
            actual_token_cost_relative_difference=mismatch,
            budget_matched=mismatch <= 0.05 and all(v["budget_complete"] for v in results.values()),
            gain_difference_active5_minus_all=difference["gain"],
            paired_puzzle_bootstrap_ci95=difference["gain_ci95_bootstrap"],
            uncertainty_scope=(
                "Puzzle resampling for one training seed; not training-seed uncertainty"
            ),
            interpretation="Single-seed exploratory screen; requires predeclared replication",
        )
        save_report(summary, args.out / "comparison.json")
        manifest["status"] = "completed"
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        write_manifest()


if __name__ == "__main__":
    main()
