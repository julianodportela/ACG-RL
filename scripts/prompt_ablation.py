"""Paired greedy prompt-format comparison on one frozen development subset."""

import argparse
import copy
import importlib.metadata
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acg_rl.data import read_tasks
from acg_rl.evaluation import HFSolver, evaluate, save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument(
        "--prompt-versions",
        nargs="+",
        choices=["original", "length-matched-v1"],
        default=["original", "length-matched-v1"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    split, tasks = read_tasks(args.data)
    if split != "hard_dev" or args.out.exists():
        parser.error("Use frozen hard_dev data and a fresh output directory")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Prompt ablation requires its allocated GPU")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    resident = HFSolver(args.model, args.revision, args.max_new_tokens, args.seed)
    if args.revision and len(args.revision) == 40 and resident.resolved_revision != args.revision:
        raise RuntimeError("Loaded base-model revision does not match the pinned commit")
    for version in args.prompt_versions:
        solver = copy.copy(resident)
        solver.prompt_version = version
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            completions = list(pool.map(solver, tasks))
        cached = {task.id: result for task, result in zip(tasks, completions, strict=True)}
        metadata = dict(
            backend="hf",
            model=args.model,
            revision=args.revision,
            resolved_revision=resident.resolved_revision,
            seed=args.seed,
            max_new_tokens=args.max_new_tokens,
            enable_thinking=False,
            do_sample=False,
            prompt_version=version,
            gpu=torch.cuda.get_device_name(),
            job_id=os.environ.get("SLURM_JOB_ID"),
            hostname=platform.node(),
            python=platform.python_version(),
            cuda=torch.version.cuda,
            cudnn_sdp_enabled=resident.cudnn_sdp_enabled,
            packages={
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "accelerate")
            },
            workers=args.workers,
            elapsed_seconds=time.monotonic() - started,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
        )
        report = evaluate(args.data, lambda task, cached=cached: cached[task.id], metadata)
        save_report(report, args.out / f"{version}.json")
        print(
            json.dumps(
                dict(
                    version=version,
                    count=report["count"],
                    accuracy=report["accuracy"],
                    valid=report["format_valid_rate"],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
