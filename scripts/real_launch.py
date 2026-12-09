"""Snapshot the code into a run directory and submit a real-data Slurm job.

Never uses priority partitions or the priority account. Arguments after `--` go to the target
script; the literal token {run} is replaced by the run directory and {data} by the data root.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-real")
ACCOUNT = "pi_jks79"
REVISIONS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
}


def snapshot_code(code: Path):
    if code.exists():
        shutil.rmtree(code)
    (code / "src" / "acg_rl").mkdir(parents=True)
    for sub in ("real", "v2"):
        shutil.copytree(ROOT / "src" / "acg_rl" / sub, code / "src" / "acg_rl" / sub,
                        ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("__init__.py", "tasks.py"):
        shutil.copy(ROOT / "src" / "acg_rl" / name, code / "src" / "acg_rl" / name)
    (code / "scripts").mkdir()
    for path in (ROOT / "scripts").glob("real_*"):
        shutil.copy(path, code / "scripts" / path.name)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    (code / "GIT.txt").write_text(f"commit {commit}\nstatus:\n{status}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--script", required=True)
    p.add_argument("--partition", default="gpu_b200,gpu_h200,gpu_h100")
    p.add_argument("--gpus", default="1")
    p.add_argument("--time", default="12:00:00")
    p.add_argument("--mem", default="64G")
    p.add_argument("--cpus", default="4")
    p.add_argument("--resubmit", action="store_true")
    p.add_argument("--constraint")
    p.add_argument("--dry-run", action="store_true")
    args, rest = p.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if any("priority" in part for part in args.partition.split(",")):
        raise SystemExit("Refusing a priority partition")
    run = SCRATCH / "runs" / args.name
    if run.exists() and not args.resubmit:
        raise SystemExit(f"Run directory exists: {run} (use --resubmit to resume)")
    code = run / "code"
    if not args.resubmit:
        run.mkdir(parents=True)
        snapshot_code(code)
    script_args = []
    for a in rest:
        a = a.replace("{run}", str(run)).replace("{data}", str(SCRATCH / "data" / "norm"))
        a = a.replace("{runs}", str(SCRATCH / "runs"))
        script_args.append(a)
    if "--model" in script_args and "--revision" not in script_args:
        model = script_args[script_args.index("--model") + 1]
        if model in REVISIONS:
            script_args += ["--revision", REVISIONS[model]]
    command = [
        "sbatch", "--parsable", f"--account={ACCOUNT}", f"--partition={args.partition}",
        f"--gpus={args.gpus}", f"--time={args.time}", f"--mem={args.mem}",
        f"--cpus-per-task={args.cpus}", f"--job-name=acgr-{args.name}",
        f"--output={run}/slurm-%j.out", f"--export=ALL,ACG_CODE={code},ACG_RUN={run}",
    ]
    if args.constraint:
        command.append(f"--constraint={args.constraint}")
    command += [str(code / "scripts" / "real_job.sbatch"), args.script, *script_args]
    print(" ".join(command))
    if args.dry_run:
        return
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    with (SCRATCH / "jobs.tsv").open("a") as stream:
        stream.write("\t".join([time.strftime("%F %T"), job, args.name, args.partition,
                                " ".join(sys.argv[1:])]) + "\n")
    print(f"submitted {job} -> {run}")


if __name__ == "__main__":
    main()
