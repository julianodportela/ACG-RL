"""Submit the frozen production study on Bouchet. Existing submissions are idempotent."""

import argparse
import fcntl
import json
import shutil
import subprocess
import sys

from v2_transfer_design import PANELS, ROOT, SCRATCH, sha

STUDY = SCRATCH / "transfer-20261128"
RUNS = SCRATCH / "runs"
PREFIX = "transfer28-"


def planned_jobs(phase, design):
    panels = STUDY / "panels"
    test, dev = panels / "transfer.jsonl", panels / "feedback.jsonl"
    old = SCRATCH / "space/eval_v1.jsonl"
    parent = RUNS / design["ancestry"]["run"]
    saved = [(s, RUNS / f"v2-{s}-lr5e5-uniform") for s in ("8b", "14b")]
    if phase == "saved":
        for size, uniform in saved:
            joint = RUNS / f"v2-{size}-lr5e5-joint_lr"
            # Reverse adapter order across model sizes to balance engine order.
            runs = [joint, uniform] if size == "14b" else [uniform, joint]
            yield (
                f"saved-{size}",
                "v2_eval_adapters.py",
                "gpu_h100,scavenge_gpu",
                "h100:1",
                "11:00:00",
                uniform,
                [
                    "--eval-set",
                    test,
                    "--label",
                    "transfer",
                    "--runs",
                    *runs,
                    "--strict",
                    "--output-root",
                    "{run}",
                    "--base-out",
                    "{run}/base/eval/transfer",
                    "--max-tokens",
                    24576,
                    "--chunk-cells",
                    2,
                ],
            )
        yield (
            "parent",
            "v2_eval_adapters.py",
            "gpu,scavenge_gpu",
            "l40s:1",
            "04:00:00",
            parent,
            [
                "--eval-set",
                dev,
                "--label",
                "feedback",
                "--runs",
                parent,
                "--strict",
                "--output-root",
                "{run}",
                "--chunk-cells",
                2,
            ],
        )
    elif phase == "replicate":
        for size, arm in design["replication_order"]:
            source = RUNS / f"v2-{size}-lr5e5-{arm}"
            yield (
                f"rep-{size}-{arm}",
                "v2_train.py",
                "gpu_h200",
                "h200:1",
                "23:00:00",
                source,
                [
                    "--arm",
                    arm,
                    "--seed",
                    design["replication_seed"],
                    "--eval-set",
                    old,
                    "--ood-cells",
                    *design["fresh_cells"],
                    "--final-set",
                    test,
                    "--feedback-set",
                    dev,
                    "--out",
                    "{run}",
                    "--lr",
                    "5e-5",
                    "--vllm-mem",
                    "0.55",
                    "--eval-every",
                    0,
                    "--eval-token-interval",
                    50_000_000,
                    "--token-budget",
                    100_000_000,
                    "--ckpt-every",
                    5,
                ],
            )
    elif phase == "blocks":
        for seed, stratum in design["block_order"]:
            yield (
                f"block-{seed}-{stratum}",
                "v2_train.py",
                "gpu,scavenge_gpu",
                "l40s:1",
                "06:00:00",
                parent,
                [
                    "--arm",
                    "uniform",
                    "--seed",
                    seed,
                    "--eval-set",
                    old,
                    "--ood-cells",
                    *design["fresh_cells"],
                    "--cells",
                    *design["strata"][stratum],
                    "--init-run",
                    parent,
                    "--init-manifest",
                    panels / "design.json",
                    "--final-set",
                    dev,
                    "--exclude-set",
                    test,
                    "--out",
                    "{run}",
                    "--lr",
                    "2e-5",
                    "--vllm-mem",
                    "0.55",
                    "--eval-every",
                    0,
                    "--token-budget",
                    design["block_budget"],
                    "--finish-group",
                    "--ckpt-every",
                    1,
                ],
            )


def publish_panels():
    dest = STUDY / "panels"
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(PANELS.iterdir()):
        target = dest / path.name
        if not target.exists():
            tmp = target.with_suffix(target.suffix + ".tmp")
            shutil.copyfile(path, tmp)
            tmp.replace(target)
        if sha(path) != sha(target):
            raise ValueError(f"Study input differs from the frozen copy: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["saved", "replicate", "blocks"])
    parser.add_argument("--submit", action="store_true", help="otherwise print the full commands")
    args = parser.parse_args()
    design = json.loads((PANELS / "design.json").read_text())
    if sha(SCRATCH / "space/eval_v1.jsonl") != design["old_sha256"]:
        raise ValueError("Historical evaluation set has changed")
    STUDY.mkdir(parents=True, exist_ok=True)
    with (STUDY / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish_panels()
        for name, script, partition, gpu, wall, source, flags in planned_jobs(args.phase, design):
            name = PREFIX + name
            config = json.loads((source / "config.json").read_text())
            command = [
                sys.executable,
                ROOT / "scripts/v2_launch.py",
                "--name",
                name,
                "--script",
                script,
                "--partition",
                partition,
                "--gpus",
                gpu,
                "--time",
                wall,
                "--",
                "--model",
                config["model"],
                "--revision",
                config["revision"],
                *flags,
            ]
            command = list(map(str, command))
            if not args.submit:
                print(subprocess.list2cmdline(command))
                continue
            records = [
                line.split("\t", 4) for line in (SCRATCH / "jobs.tsv").read_text().splitlines()
            ]
            known = [row[1] for row in records if len(row) >= 4 and row[2] == name]
            if known:
                print(f"{name} already submitted as {known[-1]}", flush=True)
                continue
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
