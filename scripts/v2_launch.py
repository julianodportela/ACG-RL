"""Snapshot the code into a run directory and submit a v2 Slurm job.

Never uses priority partitions or the priority account. Arguments after `--` go to the
target script; the literal token {run} is replaced by the run directory.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-v2")
ACCOUNT = "pi_jks79"


def snapshot_code(code: Path):
    if code.exists():
        shutil.rmtree(code)
    shutil.copytree(ROOT / "src", code / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(
        ROOT / "scripts", code / "scripts", ignore=shutil.ignore_patterns("__pycache__")
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT, text=True)
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, text=True
    )
    (code / "GIT.txt").write_text(
        f"commit {commit}\nstatus:\n{status}\nuntracked:\n{untracked}\ndiff:\n{diff}"
    )


def sync_live():
    """Refresh the shared live code directory from the working tree."""
    snapshot_code(SCRATCH / "code-live")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--script", required=True, help="e.g. v2_eval.py or v2_train.py")
    p.add_argument("--partition", default="scavenge_gpu")
    p.add_argument("--gpus", default="1")
    p.add_argument("--time", default="23:00:00")
    p.add_argument("--mem", default="96G")
    p.add_argument("--cpus", default="4")
    p.add_argument("--resubmit", action="store_true", help="Reuse an existing run dir (resume)")
    p.add_argument("--live", action="store_true", help="Copy the live code dir at job start")
    p.add_argument("--constraint")
    p.add_argument("--dependency")
    p.add_argument("--dry-run", action="store_true")
    args, rest = p.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if any("priority" in part for part in args.partition.split(",")):
        raise SystemExit("Refusing a priority partition")
    run = SCRATCH / "runs" / args.name
    if run.exists() and not args.resubmit:
        raise SystemExit(f"Run directory exists: {run} (use --resubmit to resume)")
    code = SCRATCH / "code-live" if args.live else run / "code"
    if args.live:
        sync_live()
        run.mkdir(parents=True, exist_ok=True)
    elif not args.resubmit:
        run.mkdir(parents=True)
        snapshot_code(code)
    script_args = [a.replace("{run}", str(run)) for a in rest]
    command = [
        "sbatch",
        "--parsable",
        f"--account={ACCOUNT}",
        f"--partition={args.partition}",
        f"--gpus={args.gpus}",
        f"--time={args.time}",
        f"--mem={args.mem}",
        f"--cpus-per-task={args.cpus}",
        f"--job-name=acg2-{args.name}",
        f"--output={run}/slurm-%j.out",
        f"--export=ALL,ACG_CODE={code},ACG_RUN={run},ACG_LIVE={int(args.live)}",
    ]
    if args.constraint:
        command.append(f"--constraint={args.constraint}")
    if args.dependency:
        command.append(f"--dependency={args.dependency}")
    command += [str(code / "scripts" / "v2_job.sbatch"), args.script, *script_args]
    print(" ".join(command))
    if args.dry_run:
        return
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    with (SCRATCH / "jobs.tsv").open("a") as stream:
        fields = [time.strftime("%F %T"), job, args.name, args.partition, args.gpus]
        stream.write("\t".join([*fields, " ".join(sys.argv[1:])]) + "\n")
    print(f"submitted {job} -> {run}")


if __name__ == "__main__":
    main()
