"""Sample completions for prompt pools with a base model (or an adapter) and grade them.

Used for (a) the per-prompt solve-count / token-cost pass of the untrained model and
(b) held-out evaluation. Resumable: each chunk of prompts is written atomically.
Per prompt it stores the number correct, every completion's token count, outcome and
extracted answer; completion texts are kept only for the first --keep-text prompts.
"""

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0, help="first N prompts of each pool (0 = all)")
    p.add_argument("--sample", type=int, default=0, help="seeded random subset of N prompts per pool")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--thinking", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--keep-text", type=int, default=64)
    p.add_argument("--vllm-mem", type=float, default=0.85)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--features", action="store_true", help="also dump base-model prompt features")
    p.add_argument("--tag", default="")
    return p.parse_args()


def main():
    args = parse()
    from acg_rl.v2.engine import TimeBudget, slurm_deadline, use_local_compile_caches

    use_local_compile_caches()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    from acg_rl.real.data import assistant_prefix, load, pool_name, render, seed_of

    if args.features:
        missing = [d for d in args.data if not (out / "features" / f"{pool_name(d)}.npy").exists()]
        if missing:
            cmd = [sys.executable, str(Path(__file__).with_name("real_features.py")), "--model", args.model,
                   "--out-dir", str(out / "features"), "--thinking", str(args.thinking), "--data", *map(str, missing)]
            if args.revision:
                cmd += ["--revision", args.revision]
            subprocess.run(cmd, check=True)
    deadline = slurm_deadline()
    deadline = None if deadline is None else deadline - 240

    from transformers import AutoTokenizer

    from acg_rl.real.grade import VERSION as GRADE_VERSION
    from acg_rl.real.grade import grade, outcome
    from acg_rl.v2.engine import generate, lora_request, make_llm, sampling_params, stop_ids

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    stops = stop_ids(tokenizer)
    llm = make_llm(
        args.model, args.revision, max_model_len=2048 + args.cap + 16,
        gpu_memory_utilization=args.vllm_mem, enable_lora=args.adapter is not None,
        max_lora_rank=args.lora_r, seed=args.seed, max_num_seqs=args.max_num_seqs,
    )
    lora = lora_request(args.adapter, 0) if args.adapter else None
    (out / "config.json").write_text(json.dumps(dict(vars(args), grade=GRADE_VERSION,
                                                     job=os.environ.get("SLURM_JOB_ID")), indent=2, default=str))
    for path in args.data:
        name = pool_name(path) + (f".{args.tag}" if args.tag else "")
        rows = load(path)
        if args.sample and args.sample < len(rows):
            import random

            keep = set(random.Random(seed_of("subset", pool_name(path))).sample(range(len(rows)), args.sample))
            rows = [r for i, r in enumerate(rows) if i in keep]
        if args.limit:
            rows = rows[: args.limit]
        folder = out / name
        (folder / "chunks").mkdir(parents=True, exist_ok=True)
        longest = 0.0
        for start in range(0, len(rows), args.chunk):
            target = folder / "chunks" / f"{start // args.chunk:04d}.jsonl.gz"
            if target.exists():
                continue
            if deadline is not None and time.time() + 1.3 * longest + 60 > deadline:
                print("time budget reached; requeue resumes", flush=True)
                raise SystemExit(3)
            part = rows[start : start + args.chunk]
            prompts = [render(r, tokenizer, args.thinking) for r in part]
            params = [
                sampling_params(n=args.n, max_tokens=args.cap, temperature=args.temperature,
                                top_p=args.top_p, top_k=args.top_k, stop_token_ids=stops,
                                seed=seed_of(args.seed, r["id"]))
                for r in part
            ]
            t0 = time.monotonic()
            generated = generate(llm, prompts, params, lora)
            t_gen = time.monotonic() - t0
            records, tokens = [], 0
            for index, (r, prompt, item) in enumerate(zip(part, prompts, generated, strict=True)):
                prefix = assistant_prefix(prompt)
                lens, kinds, preds, texts = [], [], [], []
                for token_ids, text, finished in item["completions"]:
                    res = grade(prefix + text, r["a"], r["kind"], finished, bool(args.thinking))
                    lens.append(len(token_ids))
                    kinds.append(outcome(res))
                    preds.append(res["pred"])
                    texts.append(text)
                tokens += sum(lens)
                rec = dict(id=r["id"], k=sum(x == "correct" for x in kinds), n=len(kinds),
                           tokens=lens, outcomes=kinds, preds=preds,
                           prompt_tokens=len(item["prompt_token_ids"]))
                if start + index < args.keep_text:
                    rec["texts"] = texts
                records.append(rec)
            tmp = target.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
            os.replace(tmp, target)
            seconds = time.monotonic() - t0
            longest = max(longest, seconds)
            acc = sum(rec["k"] for rec in records) / max(1, sum(rec["n"] for rec in records))
            print(f"{name} chunk {start // args.chunk}: prompts={len(part)} acc={acc:.3f} "
                  f"tokens={tokens} gen={t_gen:.0f}s grade={seconds - t_gen:.0f}s "
                  f"({tokens / max(1e-9, t_gen):.0f} tok/s)", flush=True)
        # Summary
        recs = []
        for chunk in sorted((folder / "chunks").glob("*.jsonl.gz")):
            with gzip.open(chunk, "rt") as f:
                recs += [json.loads(line) for line in f if line.strip()]
        if len(recs) != len(rows):
            raise ValueError(f"{folder}: {len(recs)} records for {len(rows)} prompts")
        total = sum(r["n"] for r in recs)
        hist = [0] * (args.n + 1)
        for r in recs:
            hist[r["k"]] += 1
        summary = dict(
            pool=name, prompts=len(recs), rollouts=total,
            acc=sum(r["k"] for r in recs) / total,
            solve_count_hist=hist,
            zero_variance=(hist[0] + hist[-1]) / len(recs),
            mean_tokens=sum(sum(r["tokens"]) for r in recs) / total,
            capped=sum(x == "capped" for r in recs for x in r["outcomes"]) / total,
            invalid=sum(x == "invalid" for r in recs for x in r["outcomes"]) / total,
            tokens=sum(sum(r["tokens"]) for r in recs),
        )
        (folder / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"SUMMARY {json.dumps(summary)}", flush=True)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
