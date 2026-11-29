"""vLLM generation and fast, resumable held-out evaluation for v2.

vLLM is imported lazily so the CPU-only parts of the package stay importable.
"""

import gzip
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

from acg_rl.v2.protocol import assistant_prefix, outcome, render, score
from acg_rl.v2.space import seed_of


class TimeBudget(Exception):
    """Raised when the job's wall-clock deadline would be crossed by the next unit of work."""


def slurm_deadline():
    """Epoch seconds at which the current Slurm job reaches its time limit (None outside Slurm)."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    import subprocess
    from datetime import datetime

    try:
        text = subprocess.run(
            ["squeue", "-h", "-j", job, "-o", "%e"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S").timestamp()
    except Exception:  # no squeue, unlimited time, or an unparseable answer
        return None


def use_local_compile_caches():
    """Point vLLM/torch-compile/Triton caches at node-local disk.

    Several jobs compiling into one NFS cache directory raised ESTALE ("Stale file handle").
    Must run before vLLM or torch inductor is imported. Recompiling per job costs ~1 minute.
    """
    root = os.path.join(os.environ.get("TMPDIR", "/tmp"), "compile-cache")
    for name, sub in (
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ):
        path = os.path.join(root, sub)
        os.makedirs(path, exist_ok=True)
        os.environ[name] = path
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


def make_llm(
    model,
    revision=None,
    *,
    max_model_len,
    gpu_memory_utilization,
    enable_lora=False,
    max_lora_rank=16,
    seed=0,
    max_num_seqs=256,
):
    from vllm import LLM

    kwargs = dict(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enable_prefix_caching=True,
        seed=seed,
        max_num_seqs=max_num_seqs,
        generation_config="vllm",  # never let model defaults override explicit sampling
    )
    if enable_lora:
        kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1)
    text_arch = _text_only_architecture(model, revision)
    if text_arch:
        # Multimodal checkpoints (Qwen3.5) load as their text-only causal LM: no vision tower,
        # and LoRA module names match adapters trained with transformers' AutoModelForCausalLM.
        kwargs["hf_overrides"] = {"architectures": [text_arch]}
    # FlashInfer's TRT-LLM kernels JIT-compile with nvcc, which these nodes lack (and the
    # cluster's CUDA modules predate torch's CUDA 13). Prefer precompiled/Triton backends.
    preferred = os.environ.get("ACG_ATTN_BACKEND", "FLASH_ATTN")
    backends = [preferred] + [b for b in ("FLASH_ATTN", "TRITON_ATTN") if b != preferred]
    error = None
    for backend in backends:
        try:
            llm = LLM(**kwargs, attention_backend=backend)
            print(f"vLLM engine ready with attention backend {backend}", flush=True)
            return llm
        except Exception as exc:  # engine init failure: try the next backend
            error = exc
            print(f"vLLM init failed with {backend}: {type(exc).__name__}: {exc}", flush=True)
    raise RuntimeError(f"No usable attention backend: {error}")


TEXT_ONLY = {
    "Qwen3_5ForConditionalGeneration": "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForConditionalGeneration": "Qwen3_5MoeForCausalLM",
}


def _text_only_architecture(model, revision):
    from transformers import AutoConfig

    architectures = AutoConfig.from_pretrained(model, revision=revision).architectures or []
    return next((TEXT_ONLY[a] for a in architectures if a in TEXT_ONLY), None)


def sampling_params(
    *,
    n,
    max_tokens,
    temperature,
    top_p=1.0,
    top_k=0,
    seed=None,
    stop_token_ids=None,
    presence_penalty=0.0,
):
    from vllm import SamplingParams

    return SamplingParams(
        n=n,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=presence_penalty,
        frequency_penalty=0.0,
        seed=seed,
        stop_token_ids=stop_token_ids,
        skip_special_tokens=True,
    )


def stop_ids(tokenizer):
    ids = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        value = tokenizer.convert_tokens_to_ids(token)
        if isinstance(value, int) and value >= 0 and value != tokenizer.unk_token_id:
            ids.append(value)
    return ids


def lora_request(path, step):
    if path is None:
        return None
    from vllm.lora.request import LoRARequest

    return LoRARequest(f"adapter-{step}", int(step) + 1, str(path))


def generate(llm, prompts, params, lora=None):
    """Return per prompt: prompt_token_ids and a list of (token_ids, text, finished)."""
    outputs = llm.generate(prompts, params, lora_request=lora, use_tqdm=False)
    result = []
    for out in outputs:
        completions = []
        for comp in out.outputs:
            completions.append((list(comp.token_ids), comp.text, comp.finish_reason == "stop"))
        result.append(dict(prompt_token_ids=list(out.prompt_token_ids), completions=completions))
    return result


def _score_row(task, cell, sample, token_ids, text, finished, tokenizer, prefix_caps, prefix=""):
    result = score(prefix + text, task, finished)
    row = dict(
        cell=cell,
        task_id=task.id,
        sample=sample,
        n_tokens=len(token_ids),
        outcome=outcome(result),
        **result,
    )
    at, outcomes = {}, {}
    for cap in prefix_caps:
        if len(token_ids) <= cap:
            prefix_result = result
        else:
            decoded = tokenizer.decode(token_ids[:cap], skip_special_tokens=True)
            prefix_result = score(prefix + decoded, task, False)
        at[str(cap)] = prefix_result["correct"]
        outcomes[str(cap)] = outcome(prefix_result)
    row["correct_at_cap"] = at
    row["outcome_at_cap"] = outcomes
    return row


def evaluate(
    llm,
    tokenizer,
    eval_set: dict,
    out_dir: Path,
    *,
    samples: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    eval_seed: int,
    presence_penalty: float = 0.0,
    lora=None,
    chunk_cells: int = 6,
    save_text: bool = True,
    prefix_caps=(),
    log=print,
    deadline=None,
):
    """Resumable: each chunk of cells is written atomically and skipped on restart.

    With a deadline (epoch seconds), raises TimeBudget instead of starting a chunk that would
    likely not finish in time (estimated from the slowest chunk so far).
    """
    out_dir = Path(out_dir)
    (out_dir / "chunks").mkdir(parents=True, exist_ok=True)
    names = sorted(eval_set)
    _check_layout(out_dir, names, chunk_cells)
    stops = stop_ids(tokenizer)
    started = time.monotonic()
    longest = 0.0
    for index in range(0, len(names), chunk_cells):
        chunk = names[index : index + chunk_cells]
        path = out_dir / "chunks" / f"{index // chunk_cells:03d}.jsonl.gz"
        if path.exists():
            continue
        if deadline is not None and time.time() + 1.25 * longest + 120 > deadline:
            raise TimeBudget(f"stopping before eval chunk {index // chunk_cells}")
        tasks = [(name, task) for name in chunk for task in eval_set[name]]
        prompts = [render(task, tokenizer) for _, task in tasks]
        params = [
            sampling_params(
                n=samples,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed_of(eval_seed, task.id) % (2**31 - 1),
                presence_penalty=presence_penalty,
                stop_token_ids=stops,
            )
            for _, task in tasks
        ]
        t0 = time.monotonic()
        generated = generate(llm, prompts, params, lora)
        rows = []
        for (name, task), item, prompt in zip(tasks, generated, prompts, strict=True):
            prefix = assistant_prefix(prompt)
            for sample, (token_ids, text, finished) in enumerate(item["completions"]):
                row = _score_row(
                    task, name, sample, token_ids, text, finished, tokenizer, prefix_caps, prefix
                )
                row["prompt_tokens"] = len(item["prompt_token_ids"])
                if save_text:
                    row["text"] = text
                rows.append(row)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        os.replace(tmp, path)
        tokens = sum(r["n_tokens"] for r in rows)
        seconds = max(1e-9, time.monotonic() - t0)
        longest = max(longest, seconds)
        log(
            f"eval chunk {index // chunk_cells}: cells={chunk} rows={len(rows)} "
            f"tokens={tokens} {seconds:.0f}s ({tokens / seconds:.0f} tok/s)"
        )
    rows = read_rows(out_dir)
    expected = {
        (name, task.id, index)
        for name, tasks in eval_set.items()
        for task in tasks
        for index in range(samples)
    }
    actual = {(row["cell"], row["task_id"], row["sample"]) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f"{out_dir}: evaluation rows differ from the requested puzzles or samples")
    summary = summarize(rows, prefix_caps)
    summary["elapsed_seconds_this_session"] = time.monotonic() - started
    tmp = out_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(out_dir / "summary.json")
    return summary


def _check_layout(out_dir: Path, names, chunk_cells):
    """Refuse to resume chunks written with a different cell list or chunk size."""
    layout = dict(cells=list(names), chunk_cells=chunk_cells)
    path = out_dir / "layout.json"
    if path.exists():
        if json.loads(path.read_text()) != layout:
            raise SystemExit(f"{out_dir}: existing chunks use a different layout")
        return
    first = out_dir / "chunks" / "000.jsonl.gz"
    if first.exists():  # written before layout files existed: infer from the first chunk
        with gzip.open(first, "rt") as stream:
            cells = sorted({json.loads(line)["cell"] for line in stream if line.strip()})
        if cells != sorted(names[:chunk_cells]):
            raise SystemExit(f"{out_dir}: existing chunk 000 covers {len(cells)} other cells")
    path.write_text(json.dumps(layout) + "\n")


def read_rows(out_dir: Path):
    rows = []
    for path in sorted((Path(out_dir) / "chunks").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def summarize(rows, prefix_caps=()):
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[row["cell"]].append(row)
    cells = {}
    for name, items in sorted(by_cell.items()):
        groups = defaultdict(list)
        for row in items:
            groups[row["task_id"]].append(row)
        n = len(items)
        tokens = sorted(r["n_tokens"] for r in items)
        mixed = sum(1 for g in groups.values() if 0 < sum(r["correct"] for r in g) < len(g))
        informative = sum(
            1
            for g in groups.values()
            if any(r["correct"] for r in g) and any(r["outcome"] == "wrong" for r in g)
        )
        cells[name] = dict(
            n=n,
            puzzles=len(groups),
            acc=sum(r["correct"] for r in items) / n,
            wrong=sum(r["outcome"] == "wrong" for r in items) / n,
            capped=sum(r["capped"] for r in items) / n,
            invalid=sum(r["outcome"] == "invalid" for r in items) / n,
            solved_any=sum(1 for g in groups.values() if any(r["correct"] for r in g))
            / len(groups),
            mixed_group_rate=mixed / len(groups),
            informative_group_rate=informative / len(groups),
            mean_tokens=sum(tokens) / n,
            p50_tokens=tokens[n // 2],
            p90_tokens=tokens[min(n - 1, int(0.9 * n))],
            acc_at_cap={
                str(cap): sum(r["correct_at_cap"][str(cap)] for r in items) / n
                for cap in prefix_caps
            },
        )
    accs = [c["acc"] for c in cells.values()]
    return dict(
        cells=cells,
        n_cells=len(cells),
        macro_acc=math.fsum(accs) / len(accs) if accs else None,
        rows=len(rows),
        completion_tokens=sum(r["n_tokens"] for r in rows),
        macro_acc_at_cap={
            str(cap): math.fsum(c["acc_at_cap"][str(cap)] for c in cells.values()) / len(cells)
            for cap in prefix_caps
        }
        if cells
        else {},
    )
