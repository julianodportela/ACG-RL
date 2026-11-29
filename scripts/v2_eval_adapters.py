"""Evaluate a base model and many final adapters on one eval set with a single vLLM engine.

For each run directory that has final_adapter/ and was trained from --model, writes
<run>/eval/<label>/; the base model goes to <base-out>. Finished outputs (summary.json) are
skipped, so the script can be re-run as more runs finish. Adapters are hot-swapped (LoRA).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--eval-set", type=Path, required=True)
    p.add_argument("--label", required=True, help="output name under each run's eval/")
    p.add_argument("--output-root", type=Path, help="write each adapter below this study directory")
    p.add_argument("--strict", action="store_true", help="require every named adapter and revision")
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--base-out", type=Path, help="also evaluate the base model here")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--eval-seed", type=int, default=144)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--gpu-mem", type=float, default=0.9)
    p.add_argument("--chunk-cells", type=int, default=6)
    args = p.parse_args()

    from acg_rl.v2.engine import (
        TimeBudget,
        evaluate,
        lora_request,
        make_llm,
        slurm_deadline,
        use_local_compile_caches,
    )

    use_local_compile_caches()
    job_end = slurm_deadline()
    deadline = None if job_end is None else job_end - 300
    from transformers import AutoTokenizer

    from acg_rl.v2.protocol import render
    from acg_rl.v2.space import load_eval_set

    eval_set = load_eval_set(args.eval_set)
    jobs = []
    for index, run in enumerate(args.runs):
        config_path, adapter = run / "config.json", run / "final_adapter"
        parent = args.output_root / run.name if args.output_root else run
        out = parent / "eval" / args.label
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        if (
            not (adapter / "adapter_model.safetensors").is_file()
            or config.get("model") != args.model
        ):
            if args.strict:
                p.error(f"missing or incompatible adapter {run}")
            continue
        if args.strict and config.get("revision") != args.revision:
            p.error(f"model revision differs for {run}")
        jobs.append((run.name, (adapter, index + 1), out))
    if args.base_out:
        jobs.append(("base", None, args.base_out))
    prefix_caps = [c for c in (4096, 8192, 12288, 16384) if c < args.max_tokens]
    pending = []
    for name, adapter, out in jobs:
        meta = dict(
            model=args.model,
            revision=args.revision,
            adapter=str(adapter[0]) if adapter else None,
            eval_set=str(args.eval_set),
            samples=args.samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            eval_seed=args.eval_seed,
        )
        if args.strict:
            meta["eval_sha256"] = hashlib.sha256(args.eval_set.read_bytes()).hexdigest()
            if adapter:
                with (adapter[0] / "adapter_model.safetensors").open("rb") as stream:
                    meta["adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        meta_path = out / "meta.json"
        if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
            raise SystemExit(f"{out}: existing evaluation uses different settings")
        if (out / "summary.json").exists():
            if args.strict and not meta_path.exists():
                raise SystemExit(f"{out}: completed evaluation lacks provenance")
            continue
        out.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        pending.append((name, adapter, out))
    if not pending:
        print("nothing to evaluate", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    prompt_max = max(
        len(tokenizer(render(task, tokenizer), add_special_tokens=False)["input_ids"])
        for tasks in eval_set.values()
        for task in tasks
    )
    llm = make_llm(
        args.model,
        args.revision,
        max_model_len=prompt_max + args.max_tokens + 16,
        gpu_memory_utilization=args.gpu_mem,
        enable_lora=any(adapter for _, adapter, _ in pending),
        max_lora_rank=args.lora_rank,
    )
    for name, adapter, out in pending:
        started = time.monotonic()
        try:
            summary = evaluate(
                llm,
                tokenizer,
                eval_set,
                out,
                samples=args.samples,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                eval_seed=args.eval_seed,
                presence_penalty=args.presence_penalty,
                lora=lora_request(adapter[0], adapter[1]) if adapter else None,
                chunk_cells=args.chunk_cells,
                prefix_caps=prefix_caps,
                log=lambda message, tag=name: print(f"[{tag}] {message}", flush=True),
                deadline=deadline,
            )
        except TimeBudget as stop:
            print(f"time budget reached ({stop}); re-run to resume", flush=True)
            raise SystemExit(3) from None
        print(
            f"EVAL {args.label} {name}: macro={summary['macro_acc']:.4f} "
            f"({time.monotonic() - started:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
