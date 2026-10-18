#!/usr/bin/env python3
"""Queue evaluations in one reusable Bouchet allocation, with a resident model."""

import argparse
import copy
import fcntl
import importlib.metadata
import json
import os
import platform
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "runs/bouchet-session"
JOB_NAME = "acg-qwen17-session"
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PUBLICATION_GRACE_SECONDS = 60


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
        timeout=15,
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


def enqueue(
    data, output, max_new_tokens=2048, seed=42, partition=None, walltime="02:00:00", workers=None
):
    data, output = Path(data).resolve(), Path(output).resolve()
    if not data.is_file():
        raise FileNotFoundError(data)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if workers is not None and (type(workers) is not int or workers not in range(1, 5)):
        raise ValueError("workers must be between one and four")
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
            job_id = (
                subprocess.check_output(command, text=True, cwd=ROOT, timeout=30)
                .strip()
                .split(";")[0]
            )
            if not job_id.isdecimal():
                raise RuntimeError(
                    "Invalid job ID returned by sbatch; inspect squeue before retrying"
                )
            write_json(STATE / "active.json", {"job_id": job_id, "job_name": JOB_NAME})
        queue = STATE / job_id
        queue.mkdir(parents=True, exist_ok=True)
        if workers is not None:
            write_json(queue / "settings.json", {"workers": workers})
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
        else:
            # Each call owns its decoding settings; model weights remain shared.
            solver = copy.copy(solver)
        if solver.resolved_revision != REVISION or solver.model.device.type != "cuda":
            raise RuntimeError("Resident solver does not match the pinned GPU model")
        solver.max_new_tokens = request["max_new_tokens"]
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
            "worker_pid": os.getpid(),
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
        report["metadata"]["gpu_memory_scope"] = "shared_session_high_water_mark"
        save_report(report, output)
        request.update(state="completed", accuracy=report["accuracy"], count=report["count"])
    except Exception as error:
        request.update(state="failed", error=f"{type(error).__name__}: {error}")
    request["finished_at"] = time.time()
    write_json(path, request)
    print(json.dumps(request), flush=True)
    return solver


def wait_for_report(path, timeout=21600):
    """Wait for completion and cross-node NFS publication without replaying work."""
    deadline = time.monotonic() + timeout
    completed_at = gone_at = None
    checked_at = 0
    while time.monotonic() < deadline:
        request = json.loads(Path(path).read_text())
        now = time.monotonic()
        if request["state"] == "failed":
            raise RuntimeError(request["error"])
        if request["state"] == "completed":
            completed_at = completed_at or now
            try:
                return json.loads(Path(request["output"]).read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                if now - completed_at >= PUBLICATION_GRACE_SECONDS:
                    raise RuntimeError(
                        "Completed report remains unavailable after publication grace"
                    ) from None
        elif now - checked_at >= 15:
            checked_at = now
            if active_job() == request["job_id"]:
                gone_at = None
            else:
                gone_at = gone_at or now
                if now - gone_at >= PUBLICATION_GRACE_SECONDS:
                    raise RuntimeError("Allocation ended before the evaluation completed")
        time.sleep(1)
    raise TimeoutError("Evaluation wait timed out; the allocation was not cancelled")


def prepare_solver(solver, request):
    from acg_rl.evaluation import HFSolver

    if solver is None:
        solver = HFSolver(MODEL, REVISION, request["max_new_tokens"], request["seed"])
    # Up to four request threads share the allocated CPUs and read-only weights.
    solver.torch.set_num_threads(1)
    return solver


def concurrency(queue):
    try:
        workers = json.loads((queue / "settings.json").read_text())["workers"]
    except FileNotFoundError:
        workers = 1
    if type(workers) is not int or workers not in range(1, 5):
        raise ValueError("Invalid session concurrency setting")
    return min(workers, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))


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
        prepared = False
        pending = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            while True:
                for future in list(pending):
                    if future.done():
                        future.result()
                        del pending[future]
                limit = concurrency(queue)
                for path in sorted(queue.glob("request-*.json")):
                    if len(pending) >= limit:
                        break
                    if path in pending.values():
                        continue
                    request = json.loads(path.read_text())
                    if request["state"] == "queued":
                        try:
                            if not prepared:
                                solver = prepare_solver(solver, request)
                                prepared = True
                        except Exception as error:
                            request.update(state="failed", error=f"{type(error).__name__}: {error}")
                            write_json(path, request)
                            continue
                        future = pool.submit(process_request, path, solver)
                        pending[future] = path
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
    parser.add_argument(
        "--wait", action="store_true", help="Wait for the report, including publication delays"
    )
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 5),
        help="Concurrent evaluations; increase only after measuring throughput",
    )
    args = parser.parse_args()
    if args.serve:
        serve()
    else:
        if args.output is None:
            parser.error("--output is required")
        request = enqueue(
            args.data,
            args.output,
            args.max_new_tokens,
            args.seed,
            args.partition,
            args.time,
            args.workers,
        )
        print(f"Queued in GPU job {json.loads(request.read_text())['job_id']}")
        print(f"Status: {request}")
        print(f"Report: {args.output.resolve()}")
        if args.wait:
            report = wait_for_report(request)
            print(
                json.dumps({key: report[key] for key in ("count", "accuracy", "format_valid_rate")})
            )


if __name__ == "__main__":
    main()
