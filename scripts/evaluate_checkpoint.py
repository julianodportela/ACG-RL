"""Pinned development evaluation and unchanged/disabled-adapter controls."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from acg_rl.comparison import MODEL_REVISION, compare_control
from acg_rl.data import digest, read_tasks
from acg_rl.evaluation import HFSolver, evaluate, save_report


def run_report(args, solver, tasks, checkpoint, output):
    torch = solver.torch
    started = time.monotonic()
    prompt_ids = [
        solver.tokenizer.apply_chat_template(
            [{"role": "user", "content": task.prompt()}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for task in tasks
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completions = list(pool.map(solver, tasks))
    cached = {task.id: result for task, result in zip(tasks, completions, strict=True)}
    metadata = dict(
        backend="hf",
        model=args.model,
        resolved_revision=solver.resolved_revision,
        seed=42,
        max_new_tokens=args.max_new_tokens,
        prompt_version="original",
        enable_thinking=False,
        do_sample=False,
        gpu=torch.cuda.get_device_name(),
        dtype=str(next(solver.model.parameters()).dtype),
        attention_implementation=solver.model.config._attn_implementation,
        cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
        flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
        mem_efficient_sdp_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
        math_sdp_enabled=torch.backends.cuda.math_sdp_enabled(),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        workers=args.workers,
        cuda=torch.version.cuda,
        device_capability=list(torch.cuda.get_device_capability()),
        prompt_tokenization_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
        packages={
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "accelerate", "peft", "trl")
        },
        checkpoint=checkpoint,
        hostname=platform.node(),
        job_id=os.environ.get("SLURM_JOB_ID"),
        elapsed_seconds=time.monotonic() - started,
        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
    )
    report = evaluate(args.data, lambda task: cached[task.id], metadata)
    save_report(report, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "accuracy": report["accuracy"],
                "tokens": report["output_tokens"],
            }
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--disable-adapter", action="store_true")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    split, tasks = read_tasks(args.data)
    if split != "hard_dev" or args.out.exists():
        parser.error("Use development data and a fresh output directory")
    if args.revision != MODEL_REVISION:
        parser.error("This experiment requires its pinned base revision")
    if args.controls and (args.adapter or args.disable_adapter):
        parser.error("Controls create their own no-op adapter")
    if args.disable_adapter and not args.adapter:
        parser.error("--disable-adapter requires --adapter")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("Commit experiment code before accepted evaluation")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Use an allocated GPU")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    solver = HFSolver(args.model, args.revision, args.max_new_tokens, 42)
    if solver.resolved_revision != args.revision:
        raise RuntimeError("Loaded base revision mismatch")
    checkpoint = {"kind": "base", "model": args.model, "revision": args.revision}
    if args.controls:
        base = run_report(args, solver, tasks, checkpoint, args.out / "base-first.json")
        repeat = run_report(args, solver, tasks, checkpoint, args.out / "base-repeat.json")
        solver.model = get_peft_model(
            solver.model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0,
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                revision=args.revision,
            ),
        )
        solver.model.eval()
        with solver.model.disable_adapter():
            disabled = run_report(
                args,
                solver,
                tasks,
                {**checkpoint, "kind": "disabled-no-op-adapter"},
                args.out / "adapter-disabled.json",
            )
        result = {
            "repeat": compare_control(base, repeat),
            "disabled_adapter": compare_control(base, disabled),
        }
        save_report(result, args.out / "controls.json")
        if not all(value["passed"] for value in result.values()):
            raise RuntimeError("Execution controls failed; do not launch training comparisons")
        return
    if args.adapter:
        adapter_config = json.loads((args.adapter / "adapter_config.json").read_text())
        if adapter_config.get("revision") != args.revision:
            raise RuntimeError("Adapter does not record the pinned base revision")
        if adapter_config.get("base_model_name_or_path") != args.model:
            raise RuntimeError("Adapter base model identity mismatch")
        adapter_tokenizer = AutoTokenizer.from_pretrained(args.adapter)
        for task in tasks:
            messages = [{"role": "user", "content": task.prompt()}]
            settings = dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if adapter_tokenizer.apply_chat_template(
                messages, **settings
            ) != solver.tokenizer.apply_chat_template(messages, **settings):
                raise RuntimeError("Adapter tokenizer differs from the base protocol")
        solver.model = PeftModel.from_pretrained(solver.model, args.adapter)
        solver.model.eval()
        checkpoint.update(
            kind="disabled-adapter" if args.disable_adapter else "adapter",
            adapter=str(args.adapter.resolve()),
            adapter_sha256=digest(args.adapter / "adapter_model.safetensors"),
            adapter_config_sha256=digest(args.adapter / "adapter_config.json"),
            training_config_sha256=digest(args.adapter.parent / "run_config.json"),
        )
    context = solver.model.disable_adapter() if args.disable_adapter else nullcontext()
    with context:
        run_report(args, solver, tasks, checkpoint, args.out / "original.json")


if __name__ == "__main__":
    main()
