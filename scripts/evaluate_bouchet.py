#!/usr/bin/env python3
"""Queue evaluations in one reusable Bouchet allocation, with a resident model."""

import argparse
import fcntl
import importlib.metadata
import json
import os
import platform
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "runs/bouchet-session"
JOB_NAME = "acg-qwen17-session"
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@contextmanager
def locked():
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "submit.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def active_job():
    try:
        active = json.loads((STATE / "active.json").read_text())
    except FileNotFoundError:
        active = None
    records = subprocess.check_output(
        ["squeue", "--me", "-h", "-o", "%i|%T|%j|%Z"],
        text=True,
    )
    discovered = []
    for row in records.splitlines():
        job_id, state, name, directory = row.split("|", 3)
        ours = name == JOB_NAME and Path(directory).resolve() == ROOT
        if ours and state in {"RUNNING", "PENDING", "CONFIGURING"}:
            discovered.append(job_id)
        if active is None or job_id != active["job_id"]:
            continue
        if name != active["job_name"] or Path(directory).resolve() != ROOT:
            raise RuntimeError("Recorded allocation does not belong to this evaluation session")
        if state in {"RUNNING", "PENDING", "CONFIGURING"}:
            return job_id
    if len(discovered) > 1:
        raise RuntimeError("Multiple evaluation sessions exist; inspect squeue before submitting")
    return discovered[0] if discovered else None


def enqueue(data, output, max_new_tokens=2048, seed=42, partition=None, walltime="02:00:00"):
    data, output = Path(data).resolve(), Path(output).resolve()
    if not data.is_file():
        raise FileNotFoundError(data)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    with locked():
        if output.exists():
            raise FileExistsError(output)
        job_id = active_job()
        if job_id is None:
            STATE.mkdir(parents=True, exist_ok=True)
            command = [
                "sbatch",
                "--parsable",
                "--account=pi_ref4",
                f"--time={walltime}",
                f"--chdir={ROOT}",
                f"--output={STATE}/slurm-%j.log",
            ]
            if partition:
                command += [f"--partition={partition}"]
            command += [str(ROOT / "scripts/bouchet_session.sbatch")]
            job_id = subprocess.check_output(command, text=True, cwd=ROOT).strip().split(";")[0]
            if not job_id.isdecimal():
                raise RuntimeError(
                    "Invalid job ID returned by sbatch; inspect squeue before retrying"
                )
            write_json(STATE / "active.json", {"job_id": job_id, "job_name": JOB_NAME})
        queue = STATE / job_id
        queue.mkdir(parents=True, exist_ok=True)
        for path in queue.glob("request-*.json"):
            previous = json.loads(path.read_text())
            if previous["output"] == str(output) and previous["state"] in {"queued", "running"}:
                raise FileExistsError(f"An evaluation is already queued for {output}")
        request = queue / f"request-{time.time_ns()}-{uuid.uuid4().hex}.json"
        write_json(
            request,
            {
                "job_id": job_id,
                "state": "queued",
                "data": str(data),
                "output": str(output),
                "max_new_tokens": max_new_tokens,
                "seed": seed,
            },
        )
        return request


def process_request(path, solver=None):
    """Only the GPU worker imports model dependencies; failures do not kill it."""
    request = json.loads(path.read_text())
    request.update(state="running", started_at=time.time())
    write_json(path, request)
    try:
        import torch
        from transformers import set_seed

        from acg_rl.evaluation import HFSolver, evaluate, save_report

        output = Path(request["output"])
        if output.exists():
            raise FileExistsError(output)
        if not torch.cuda.is_available():
            raise RuntimeError("The evaluation worker requires its allocated GPU")
        set_seed(request["seed"])
        resident_model_reused = solver is not None
        if solver is None:
            solver = HFSolver(MODEL, REVISION, request["max_new_tokens"], request["seed"])
        if solver.resolved_revision != REVISION or solver.model.device.type != "cuda":
            raise RuntimeError("Resident solver does not match the pinned GPU model")
        solver.max_new_tokens = request["max_new_tokens"]
        torch.cuda.reset_peak_memory_stats()
        metadata = {
            "backend": "hf",
            "model": MODEL,
            "revision": REVISION,
            "resolved_revision": solver.resolved_revision,
            "seed": request["seed"],
            "max_new_tokens": request["max_new_tokens"],
            "enable_thinking": False,
            "do_sample": False,
            "job_id": request["job_id"],
            "gpu": torch.cuda.get_device_name(),
            "hostname": platform.node(),
            "partition": os.environ.get("SLURM_JOB_PARTITION"),
            "python": platform.python_version(),
            "cuda": torch.version.cuda,
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "accelerate")
            },
            "reusable_session": True,
            "resident_model_reused": resident_model_reused,
        }
        report = evaluate(Path(request["data"]), solver, metadata)
        report["metadata"]["elapsed_seconds"] = time.time() - request["started_at"]
        report["metadata"]["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
        save_report(report, output)
        request.update(state="completed", accuracy=report["accuracy"], count=report["count"])
    except Exception as error:
        request.update(state="failed", error=f"{type(error).__name__}: {error}")
    request["finished_at"] = time.time()
    write_json(path, request)
    print(json.dumps(request), flush=True)
    return solver


def serve(initial_solver=None):
    """Stay alive until Slurm wall time or an explicit operator cancellation."""
    job_id = os.environ["SLURM_JOB_ID"]
    queue = STATE / job_id
    queue.mkdir(parents=True, exist_ok=True)
    with (queue / "worker.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with locked():
            existing = active_job()
            if existing not in (None, job_id):
                raise RuntimeError(f"Another evaluation session is active: {existing}")
            write_json(
                STATE / "active.json",
                {
                    "job_id": job_id,
                    "job_name": os.environ.get("SLURM_JOB_NAME", JOB_NAME),
                },
            )
        write_json(queue / "ready.json", {"job_id": job_id, "pid": os.getpid()})
        print(
            f"Evaluation session {job_id} ready; retaining allocation and model until Slurm expiry",
            flush=True,
        )
        solver = initial_solver
        while True:
            for path in sorted(queue.glob("request-*.json")):
                request = json.loads(path.read_text())
                if request["state"] == "queued":
                    solver = process_request(path, solver)
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--data", type=Path, default=ROOT / "data/pilot-v1/hard_dev.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partition", help="Used only when a new allocation is necessary")
    parser.add_argument("--time", default="02:00:00", help="Wall time for a new allocation")
    args = parser.parse_args()
    if args.serve:
        serve()
    else:
        if args.output is None:
            parser.error("--output is required")
        request = enqueue(
            args.data, args.output, args.max_new_tokens, args.seed, args.partition, args.time
        )
        print(f"Queued in GPU job {json.loads(request.read_text())['job_id']}")
        print(f"Status: {request}")
        print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
