"""Chunked, resumable evaluation on held-out problems, keeping every completion's extracted answer.

Problems are generated in chunks sized to the time left before the job's deadline. Each finished
chunk is appended to <name>.part.jsonl next to the target, so one evaluation can span several
allocations; the per-problem target file is written atomically once every problem is done.
Sampling is seeded per problem, so chunking does not change which samples a problem gets.
Stored answers (preds) let a later grader re-score the same completions on a CPU.
"""

import gzip
import json
import os
import time
from pathlib import Path

PRED_CHARS = 1000


def part_path(target: Path) -> Path:
    name = target.name[: -len(".jsonl.gz")] if target.name.endswith(".jsonl.gz") else target.name
    return target.with_name(name + ".part.jsonl")


def read_part(path: Path) -> dict:
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # torn last line of a killed job: that problem is redone
                    break
                done[rec["id"]] = rec
    return done


def read_records(target: Path) -> list:
    with gzip.open(target, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize(recs, cap, exclude=()) -> dict:
    keep = [r for r in recs if r["id"] not in exclude]
    total = max(1, sum(r["n"] for r in keep))
    return dict(
        acc=sum(r["k"] for r in keep) / total,
        problems=len(keep),
        samples=max((r["n"] for r in keep), default=0),
        mean_tokens=sum(sum(r["tokens"]) for r in keep) / total,
        capped=sum(t >= cap for r in keep for t in r["tokens"]) / total,
    )


def evaluate(llm, tokenizer, items, *, samples, cap, temperature, top_p, top_k, thinking, stops, lora,
             target: Path, deadline=None, rate=None, min_chunk=32, max_chunk=512, first_chunk=128,
             safety=1.5, margin=240.0, log=print):
    """Per-problem records in item order, or None when the deadline leaves no room for the next chunk.

    rate: dict shared across calls in one process. "sec" is the estimate of seconds per completion
    used before anything was measured here (a conservative guess); after a chunk has run, "measured"
    holds the largest observed value on this GPU and "chunks" counts the chunks run in this process.
    """
    from acg_rl.real.data import assistant_prefix, render, seed_of
    from acg_rl.real.grade import grade, outcome
    from acg_rl.v2.engine import generate, sampling_params

    rate = {} if rate is None else rate
    rate.setdefault("sec", 1.0)
    rate.setdefault("chunks", 0)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(target)
    done = read_part(part)
    todo = [r for r in items if r["id"] not in done]
    while todo:
        per_problem = safety * rate.get("measured", rate["sec"]) * samples
        limit = max_chunk if "measured" in rate else first_chunk
        if deadline is not None:
            limit = min(limit, int(max(0.0, deadline - time.time() - margin) // max(per_problem, 1e-9)))
        n = min(len(todo), limit)
        if n < min(min_chunk, len(todo)):
            return None
        chunk, todo = todo[:n], todo[n:]
        t0 = time.monotonic()
        prompts = [render(r, tokenizer, thinking) for r in chunk]
        params = [
            sampling_params(n=samples, max_tokens=cap, temperature=temperature, top_p=top_p, top_k=top_k,
                            stop_token_ids=stops, seed=seed_of("eval", r["id"]))
            for r in chunk
        ]
        generated = generate(llm, prompts, params, lora)
        lines = []
        for r, prompt, item in zip(chunk, prompts, generated, strict=True):
            prefix = assistant_prefix(prompt)
            kinds, lens, preds = [], [], []
            for token_ids, text, finished in item["completions"]:
                res = grade(prefix + text, r["a"], r["kind"], finished, bool(thinking), question=r["q"])
                kinds.append(outcome(res))
                lens.append(len(token_ids))
                preds.append(None if res["pred"] is None else res["pred"][:PRED_CHARS])
            rec = dict(id=r["id"], k=sum(x == "correct" for x in kinds), n=len(kinds), tokens=lens,
                       outcomes=kinds, preds=preds)
            done[r["id"]] = rec
            lines.append(json.dumps(rec))
        with part.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        seconds = time.monotonic() - t0
        measured = seconds / max(1, n * samples)
        rate["measured"] = max(rate.get("measured", 0.0), measured)
        rate["chunks"] += 1
        log(f"  {target.parent.name}/{target.name}: {n} problems in {seconds:.0f}s "
            f"({measured:.3f}s per completion), {len(todo)} left", flush=True)
    recs = [done[r["id"]] for r in items]
    tmp = target.with_name(target.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for rec in recs:
            handle.write(json.dumps(rec) + "\n")
    os.replace(tmp, target)
    part.unlink(missing_ok=True)
    return recs
