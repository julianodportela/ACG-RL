"""Evaluate a base model or a LoRA adapter on a frozen v2 eval set with vLLM (resumable)."""

import argparse
import json
import platform
import time
from pathlib import Path


def resolve_snapshot(model, revision):
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(model, revision=revision, local_files_only=True)
    except Exception as error:  # pragma: no cover - provenance only
        return f"unresolved: {error}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--eval-set", type=Path, required=True)
    p.add_argument("--cells", nargs="*")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="model-family eval protocol (e.g. Qwen3.5 thinking: 1.5); 0 for Qwen3",
    )
    p.add_argument("--eval-seed", type=int, default=144)
    p.add_argument("--prefix-caps", type=int, nargs="*", default=[4096, 8192, 12288])
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--chunk-cells", type=int, default=6)
    p.add_argument("--no-text", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from acg_rl.v2.engine import TimeBudget, slurm_deadline, use_local_compile_caches

    use_local_compile_caches()
    job_end = slurm_deadline()
    from transformers import AutoTokenizer

    from acg_rl.v2.engine import evaluate, lora_request, make_llm
    from acg_rl.v2.protocol import VERSION, render
    from acg_rl.v2.space import load_eval_set

    args.out.mkdir(parents=True, exist_ok=True)
    eval_set = load_eval_set(args.eval_set, set(args.cells) if args.cells else None)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    prompt_max = max(
        len(tokenizer(render(task, tokenizer), add_special_tokens=False)["input_ids"])
        for tasks in eval_set.values()
        for task in tasks
    )
    meta = dict(
        model=args.model,
        revision=args.revision,
        snapshot=resolve_snapshot(args.model, args.revision),
        adapter=str(args.adapter) if args.adapter else None,
        eval_set=str(args.eval_set),
        cells=sorted(eval_set),
        puzzles=sum(len(v) for v in eval_set.values()),
        samples=args.samples,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        presence_penalty=args.presence_penalty,
        eval_seed=args.eval_seed,
        protocol=VERSION,
        prompt_max_tokens=prompt_max,
        host=platform.node(),
    )
    meta_path = args.out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        keys = ("model", "adapter", "eval_set", "samples", "max_tokens", "temperature")
        defaults = {"presence_penalty": 0.0}  # absent from meta files written before it existed
        for key in (*keys, "top_p", "top_k", "presence_penalty"):
            if old.get(key, defaults.get(key)) != meta.get(key):
                raise SystemExit(f"Refusing to resume with a different setting: {key}")
    else:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    started = time.monotonic()
    llm = make_llm(
        args.model,
        args.revision,
        max_model_len=prompt_max + args.max_tokens + 16,
        gpu_memory_utilization=args.gpu_mem,
        enable_lora=args.adapter is not None,
        max_lora_rank=args.lora_rank,
        max_num_seqs=args.max_num_seqs,
    )
    print(f"engine ready in {time.monotonic() - started:.0f}s; prompt_max={prompt_max}", flush=True)
    try:
        summary = evaluate(
            llm,
            tokenizer,
            eval_set,
            args.out,
            samples=args.samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            eval_seed=args.eval_seed,
            presence_penalty=args.presence_penalty,
            lora=lora_request(args.adapter, 0) if args.adapter else None,
            chunk_cells=args.chunk_cells,
            save_text=not args.no_text,
            prefix_caps=[c for c in args.prefix_caps if c < args.max_tokens],
            log=lambda message: print(message, flush=True),
            deadline=None if job_end is None else job_end - 300,
        )
    except TimeBudget as stop:
        print(f"time budget reached ({stop}); requeue resumes from the saved chunks", flush=True)
        raise SystemExit(3) from None
    print(
        json.dumps(
            dict(
                macro_acc=summary["macro_acc"],
                macro_acc_at_cap=summary["macro_acc_at_cap"],
                completion_tokens=summary["completion_tokens"],
                total_seconds=time.monotonic() - started,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
