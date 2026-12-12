"""Evaluate trained adapters (and the untrained model) on held-out sets with the current grader.

One vLLM engine serves every run given; the runs must share the base model, the generation cap and
the evaluation sampling settings (checked against each run's config.json). Adapters are swapped per
run. Work goes set by set across runs, so every run gets its first set (dev) before any test set.

Per run: <run>/eval-<tag>/final/<set>.jsonl.gz (per problem: k, n, tokens, outcomes, preds) and
<run>/eval-<tag>/summary.json. Problems whose text duplicates a problem of the run's training pool
are listed in the summary and left out of "acc_clean". Chunked and resumable; exit 3 = stopped
before the time limit (the job wrapper requeues), exit 4 = not even one chunk fits an allocation.
"""

import argparse
import json
import os
import time
from pathlib import Path

SETTINGS = (("model", "model"), ("revision", "revision"), ("cap", "cap"), ("thinking", "thinking"),
            ("eval_temperature", "temperature"), ("eval_top_p", "top_p"), ("eval_top_k", "top_k"),
            ("lora_r", "lora_r"))


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--runs", nargs="*", default=[], help="run directory names with final_adapter/ and config.json")
    p.add_argument("--base", help="also evaluate the untrained model; results go to <runs-root>/<BASE>/eval-<tag>")
    p.add_argument("--base-pool", type=Path, nargs="*", default=[], help="training pools whose duplicates --base flags")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--sets", type=Path, nargs="+", required=True)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--thinking", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--tag", default="g3")
    p.add_argument("--vllm-mem", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def write_json(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)


def main():
    args = parse()
    from acg_rl.v2.engine import slurm_deadline, use_local_compile_caches

    use_local_compile_caches()
    started = time.time()
    job_end = slurm_deadline()
    deadline = None if job_end is None else job_end - 300

    from acg_rl.real.data import load, pool_name, problem_key
    from acg_rl.real.evaluate import evaluate, read_records, summarize
    from acg_rl.real.grade import VERSION

    targets = []
    for name in args.runs:
        run = args.runs_root / name
        cfg = json.loads((run / "config.json").read_text())
        for key, attr in SETTINGS:
            if cfg.get(key) != getattr(args, attr):
                raise SystemExit(f"{name}: config {key}={cfg.get(key)!r} but this evaluation uses {getattr(args, attr)!r}")
        if not (run / "final_adapter" / "adapter_model.safetensors").exists():
            raise SystemExit(f"{name}: no final adapter")
        targets.append(dict(name=name, out=run / f"eval-{args.tag}", adapter=run / "final_adapter",
                            pools=[Path(cfg["pool"])]))
    if args.base:
        targets.append(dict(name=args.base, out=args.runs_root / args.base / f"eval-{args.tag}", adapter=None,
                            pools=list(args.base_pool)))
    if not targets:
        raise SystemExit("nothing to evaluate")
    pool_keys = {}
    for t in targets:
        for pool in t["pools"]:
            if str(pool) not in pool_keys:
                pool_keys[str(pool)] = {problem_key(r["q"]) for r in load(pool)}
    sets = [(pool_name(path), load(path)) for path in args.sets]

    from transformers import AutoTokenizer

    from acg_rl.v2.engine import make_llm, stop_ids

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    stops = stop_ids(tokenizer)
    llm = make_llm(args.model, args.revision, max_model_len=2048 + args.cap + 16,
                   gpu_memory_utilization=args.vllm_mem, enable_lora=any(t["adapter"] for t in targets),
                   max_lora_rank=args.lora_r, seed=args.seed, max_num_seqs=args.max_num_seqs)
    import torch
    from vllm.lora.request import LoRARequest

    gpu = torch.cuda.get_device_name()
    settings = dict(model=args.model, revision=args.revision, samples=args.samples, cap=args.cap,
                    thinking=args.thinking, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                    grade=VERSION, seed_scheme="seed_of('eval', id)")
    for i, t in enumerate(targets):
        t["lora"] = LoRARequest(f"eval-{i}", i + 1, str(t["adapter"])) if t["adapter"] else None
        t["out"].mkdir(parents=True, exist_ok=True)
        keys = set().union(*(pool_keys[str(p)] for p in t["pools"])) if t["pools"] else set()
        t["dups"] = {name: sorted(r["id"] for r in items if problem_key(r["q"]) in keys) for name, items in sets}

    def write_summary(t):
        summary = dict(run=t["name"], adapter=str(t["adapter"]) if t["adapter"] else None,
                       pools=[str(p) for p in t["pools"]], settings=settings, sets={})
        for name, _ in sets:
            target = t["out"] / "final" / f"{name}.jsonl.gz"
            if target.exists():
                recs = read_records(target)
                summary["sets"][name] = dict(summarize(recs, args.cap), acc_clean=summarize(recs, args.cap, set(t["dups"][name]))["acc"],
                                             duplicates_of_training=t["dups"][name])
        write_json(t["out"] / "summary.json", summary)
        return summary

    rate = dict(sec=1.0)
    print(f"gpu={gpu} runs={len(targets)} sets={[n for n, _ in sets]} grade={VERSION}", flush=True)
    for name, items in sets:
        for t in targets:
            target = t["out"] / "final" / f"{name}.jsonl.gz"
            if target.exists():
                continue
            t0 = time.monotonic()
            recs = evaluate(llm, tokenizer, items, samples=args.samples, cap=args.cap, temperature=args.temperature,
                            top_p=args.top_p, top_k=args.top_k, thinking=args.thinking, stops=stops, lora=t["lora"],
                            target=target, deadline=deadline, rate=rate)
            if recs is None:
                for u in targets:
                    write_summary(u)
                if rate["chunks"] == 0 and time.time() - started < 1200:
                    print("not even one evaluation chunk fits this allocation; stopping without requeue", flush=True)
                    raise SystemExit(4)
                print("time budget reached; finished chunks are kept for the requeue", flush=True)
                raise SystemExit(3)
            s = summarize(recs, args.cap)
            print(f"EVAL {t['name']} {name}: acc={s['acc']:.4f} problems={s['problems']} "
                  f"tokens={s['mean_tokens']:.0f} capped={s['capped']:.3f} ({time.monotonic() - t0:.0f}s)", flush=True)
            write_summary(t)
    for t in targets:
        summary = write_summary(t)
        print("SUMMARY", t["name"], json.dumps({k: round(v["acc"], 4) for k, v in summary["sets"].items()}), flush=True)


if __name__ == "__main__":
    main()
