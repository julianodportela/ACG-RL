"""v2 GRPO training: vLLM rollouts, rollout-driven curriculum, LoRA policy (resumable).

Per step: the selector samples cells -> fresh non-held-out puzzles -> vLLM samples a group
per prompt with the current adapter -> exact rewards -> selector update -> one on-policy
policy-gradient step on groups with mixed rewards -> adapter hot-swapped into vLLM.
Stops at --token-budget sampled completion tokens (equal-compute comparisons) or --max-steps.
"""

import argparse
import gzip
import json
import os
import pickle
import platform
import random
import shutil
import time
from pathlib import Path


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--arm", required=True)
    p.add_argument("--eval-set", type=Path, required=True)
    p.add_argument("--ood-cells", nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--token-budget", type=int, default=100_000_000)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--cap", type=int, default=12288)
    p.add_argument("--train-temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--adv-scale", choices=["none", "std"], default="none")
    p.add_argument(
        "--mask-truncated",
        action="store_true",
        help="DAPO-style overlong filtering: drop capped completions from the loss",
    )
    p.add_argument("--sel-temperature", type=float, default=0.15)
    p.add_argument("--sel-exploration", type=float, default=0.1)
    p.add_argument("--sel-decay", type=float, default=0.97)
    p.add_argument(
        "--sel-fixed",
        type=Path,
        help="static arm: screen summary.json whose per-cell rates (at --cap) stay fixed",
    )
    p.add_argument("--vllm-mem", type=float, default=0.45)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--eval-puzzles", type=int, default=8)
    p.add_argument("--eval-samples", type=int, default=2)
    p.add_argument("--final-eval-puzzles", type=int, default=24)
    p.add_argument("--final-eval-samples", type=int, default=4)
    p.add_argument("--final-eval-cap", type=int, default=16384)
    # Evaluation sampling protocol (fixed per model family; defaults are the Qwen3 protocol).
    p.add_argument("--eval-temperature", type=float, default=0.6)
    p.add_argument("--eval-top-p", type=float, default=0.95)
    p.add_argument("--eval-top-k", type=int, default=20)
    p.add_argument("--eval-presence-penalty", type=float, default=0.0)
    p.add_argument("--ckpt-every", type=int, default=5)
    p.add_argument(
        "--max-seconds",
        type=float,
        default=22.5 * 3600,
        help="wall-clock budget; the Slurm time limit also applies when it is earlier",
    )
    return p.parse_args()


def log_line(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


def main():
    args = parse()
    from acg_rl.v2.engine import TimeBudget, slurm_deadline, use_local_compile_caches

    use_local_compile_caches()
    started = time.monotonic()
    # Stop cleanly (checkpoint, exit 3 -> the job wrapper requeues) before the wall clock runs out.
    deadline = time.time() + args.max_seconds
    job_end = slurm_deadline()
    if job_end is not None:
        deadline = min(deadline, job_end - 300)
    print(f"deadline in {(deadline - time.time()) / 3600:.2f} h", flush=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"{out} is already DONE", flush=True)
        return
    ckpt = out / "ckpt"
    tmp_root = Path(os.environ.get("TMPDIR", "/tmp")) / "adapters"
    tmp_root.mkdir(parents=True, exist_ok=True)

    from acg_rl.v2.curricula import make_selector
    from acg_rl.v2.space import TaskStream, cell_name, load_eval_set, parse_cell

    eval_set = load_eval_set(args.eval_set)
    all_cells = [parse_cell(n) for n in sorted(eval_set)]
    unknown = set(args.ood_cells) - set(eval_set)
    if unknown:
        raise SystemExit(f"Unknown OOD cells: {sorted(unknown)}")
    train_cells = [c for c in all_cells if cell_name(c) not in set(args.ood_cells)]
    exclude = {t.id for tasks in eval_set.values() for t in tasks}
    stream = TaskStream(exclude, seed=args.seed + 7919)
    extra = {}
    if args.arm == "static":
        screen = json.loads(args.sel_fixed.read_text())["cells"]
        # Rate within the training cap (prefix-scored), falling back to the full-length rate.
        extra["fixed"] = {
            name: c.get("acc_at_cap", {}).get(str(args.cap), c["acc"]) for name, c in screen.items()
        }
    selector = make_selector(
        args.arm,
        train_cells,
        temperature=args.sel_temperature,
        exploration=args.sel_exploration,
        decay=args.sel_decay,
        seed=args.seed + 104729,
        **extra,
    )
    state = dict(step=0, tokens=0, prompt_tokens=0, samples=0, trained_tokens=0, evals={})

    # vLLM first: its engine process must start before CUDA is initialized here.
    from transformers import AutoTokenizer

    from acg_rl.v2.engine import (
        evaluate,
        generate,
        lora_request,
        make_llm,
        sampling_params,
        stop_ids,
    )
    from acg_rl.v2.protocol import assistant_prefix, outcome, render, score

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    stops = stop_ids(tokenizer)
    llm = make_llm(
        args.model,
        args.revision,
        max_model_len=1024 + max(args.cap, args.final_eval_cap) + 16,
        gpu_memory_utilization=args.vllm_mem,
        enable_lora=True,
        max_lora_rank=args.lora_r,
        seed=args.seed,
        max_num_seqs=args.max_num_seqs,
    )

    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from acg_rl.v2.policy import group_advantages, load_policy, train_step

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = load_policy(args.model, args.revision, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)

    if (ckpt / "state.json").exists():
        state = json.loads((ckpt / "state.json").read_text())
        set_peft_model_state_dict(
            policy, load_file(str(ckpt / "adapter" / "adapter_model.safetensors"))
        )
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cuda"))
        with (ckpt / "curriculum.pkl").open("rb") as handle:
            saved = pickle.load(handle)
        selector.__dict__.update(saved["selector"])
        stream.load_state_dict(saved["stream"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        # Drop log lines past the checkpoint (those steps are re-run).
        log = out / "train_log.jsonl"
        if log.exists():
            kept = [
                line
                for line in log.read_text().splitlines()
                if line and json.loads(line)["step"] <= state["step"]
            ]
            log.write_text("".join(k + "\n" for k in kept))
        print(f"resumed at step {state['step']} tokens {state['tokens']}", flush=True)
    else:
        (out / "config.json").write_text(
            json.dumps(
                dict(
                    vars(args),
                    eval_set=str(args.eval_set),
                    out=str(out),
                    train_cells=[cell_name(c) for c in train_cells],
                    host=platform.node(),
                    job=os.environ.get("SLURM_JOB_ID"),
                    torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(),
                ),
                indent=2,
                default=str,
            )
        )

    def save_adapter(step):
        path = tmp_root / f"step_{step:05d}"
        if not path.exists():
            policy.save_pretrained(str(path))
        for old in tmp_root.glob("step_*"):
            if old != path and int(old.name.split("_")[1]) < step - 2:
                shutil.rmtree(old, ignore_errors=True)
        return lora_request(path, step)

    def save_ckpt():
        stage = out / "ckpt.tmp"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        policy.save_pretrained(str(stage / "adapter"))
        torch.save(optimizer.state_dict(), stage / "optimizer.pt")
        with (stage / "curriculum.pkl").open("wb") as handle:
            pickle.dump(
                dict(
                    selector={k: v for k, v in selector.__dict__.items()},
                    stream=stream.state_dict(),
                    python_rng=random.getstate(),
                    torch_rng=torch.get_rng_state(),
                ),
                handle,
            )
        (stage / "state.json").write_text(json.dumps(state))
        shutil.rmtree(ckpt, ignore_errors=True)
        os.replace(stage, ckpt)

    def run_eval(
        label, puzzles, samples, cap, lora, save_text, prefix_caps=(), chunk_cells=None, until=None
    ):
        subset = {name: tasks[:puzzles] for name, tasks in eval_set.items()}
        t0 = time.monotonic()
        summary = evaluate(
            llm,
            tokenizer,
            subset,
            out / "eval" / label,
            samples=samples,
            max_tokens=cap,
            temperature=args.eval_temperature,
            top_p=args.eval_top_p,
            top_k=args.eval_top_k,
            eval_seed=144,
            presence_penalty=args.eval_presence_penalty,
            lora=lora,
            chunk_cells=chunk_cells or len(subset),
            save_text=save_text,
            prefix_caps=prefix_caps,
            log=lambda m: print(m, flush=True),
            deadline=until,
        )
        train_names = {cell_name(c) for c in train_cells}
        cells = summary["cells"]
        result = dict(
            macro_all=summary["macro_acc"],
            macro_train=sum(cells[n]["acc"] for n in cells if n in train_names)
            / max(1, len(train_names & set(cells))),
            macro_ood=(
                sum(cells[n]["acc"] for n in cells if n not in train_names)
                / max(1, len(set(cells) - train_names))
            )
            if set(cells) - train_names
            else None,
            capped=sum(c["capped"] for c in cells.values()) / len(cells),
            tokens=summary["completion_tokens"],
            seconds=time.monotonic() - t0,
        )
        state["evals"][label] = result
        print(f"EVAL {label}: {json.dumps(result)}", flush=True)
        return result

    lora = save_adapter(state["step"]) if state["step"] > 0 else None
    train_params = sampling_params(
        n=args.group,
        max_tokens=args.cap,
        temperature=args.train_temperature,
        top_p=1.0,
        top_k=0,  # vLLM: 0 disables top-k
        stop_token_ids=stops,
    )
    log_path = out / "train_log.jsonl"
    print(
        f"ready in {time.monotonic() - started:.0f}s; arm={args.arm} cells={len(train_cells)}",
        flush=True,
    )

    step_seconds, eval_seconds = [], 900.0
    while state["step"] < args.max_steps and state["tokens"] < args.token_budget:
        reserve = 1.5 * max(step_seconds[-5:], default=900.0) + 120
        if args.eval_every and (state["step"] + 1) % args.eval_every == 0:
            reserve += eval_seconds
        if time.time() + reserve > deadline:
            save_ckpt()
            print("time budget reached; checkpoint saved for requeue", flush=True)
            raise SystemExit(3)
        step = state["step"] + 1
        t0 = time.monotonic()
        cells = selector.sample(args.prompts_per_step)
        tasks = [stream.next(c) for c in cells]
        prompts = [render(t, tokenizer) for t in tasks]
        generated = generate(llm, prompts, train_params, lora)
        t_gen = time.monotonic() - t0

        outcomes, items, records = [], [], []
        step_tokens = step_prompt_tokens = 0
        informative = 0
        kinds = {"correct": 0, "wrong": 0, "capped": 0, "invalid": 0}
        for task, item, prompt in zip(tasks, generated, prompts, strict=True):
            rewards, scored = [], []
            prefix = assistant_prefix(prompt)
            for sample, (token_ids, text, finished) in enumerate(item["completions"]):
                result = score(prefix + text, task, finished)
                kind = outcome(result)
                kinds[kind] += 1
                rewards.append(result["reward"])
                scored.append((token_ids, finished))
                step_tokens += len(token_ids)
                step_prompt_tokens += len(item["prompt_token_ids"])
                records.append(
                    dict(
                        step=step,
                        cell=cell_name(task.config),
                        task_id=task.id,
                        sample=sample,
                        reward=result["reward"],
                        outcome=kind,
                        n_tokens=len(token_ids),
                        final_code=result["final_code"],
                        text=text,
                    )
                )
            outcomes.append((task.config, rewards))
            if 0 < sum(rewards) < len(rewards):
                informative += 1
                for (token_ids, finished), adv in zip(
                    scored, group_advantages(rewards, args.adv_scale), strict=True
                ):
                    if adv == 0 or (args.mask_truncated and not finished):
                        continue  # overlong filtering: capped samples count in the
                        # group baseline but contribute no gradient themselves
                    completion = list(token_ids)
                    if finished and (not completion or completion[-1] not in stops):
                        completion.append(stops[0])
                    items.append((item["prompt_token_ids"], completion, adv))
        probs_before = selector.snapshot()["probs"]
        selector.update(outcomes)

        t1 = time.monotonic()
        stats = train_step(policy, optimizer, items)
        t_train = time.monotonic() - t1

        state["step"] = step
        state["tokens"] += step_tokens
        state["prompt_tokens"] += step_prompt_tokens
        state["samples"] += sum(len(r) for _, r in outcomes)
        state["trained_tokens"] += stats["trained_tokens"]
        lora = save_adapter(step)

        with gzip.open(out / "rollouts.jsonl.gz", "at") as stream_out:
            for record in records:
                stream_out.write(json.dumps(record) + "\n")
        n = sum(kinds.values())
        sampled = {}
        for task in tasks:
            name = cell_name(task.config)
            sampled[name] = sampled.get(name, 0) + 1
        log_line(
            log_path,
            dict(
                step=step,
                elapsed=time.monotonic() - started,
                gen_seconds=round(t_gen, 1),
                train_seconds=round(t_train, 1),
                tokens=state["tokens"],
                step_tokens=step_tokens,
                mean_len=step_tokens / n,
                reward=kinds["correct"] / n,
                wrong=kinds["wrong"] / n,
                capped=kinds["capped"] / n,
                invalid=kinds["invalid"] / n,
                informative_groups=informative,
                **stats,
                sampled=sampled,
                cell_rewards={cell_name(c): sum(r) / len(r) for c, r in outcomes},
                probs=probs_before,
                estimates=selector.snapshot()["estimates"],
            ),
        )
        print(
            f"step {step} tok={state['tokens'] / 1e6:.2f}M reward={kinds['correct'] / n:.3f} "
            f"capped={kinds['capped'] / n:.3f} inf={informative}/{len(tasks)} "
            f"len={step_tokens / n:.0f} gen={t_gen:.0f}s train={t_train:.0f}s "
            f"loss={stats['loss']:.4f} gn={stats['grad_norm']:.3f}",
            flush=True,
        )
        step_seconds.append(time.monotonic() - t0)
        if args.eval_every and step % args.eval_every == 0:
            result = run_eval(
                f"step_{step:05d}", args.eval_puzzles, args.eval_samples, args.cap, lora, False
            )
            eval_seconds = result["seconds"]
        if step % args.ckpt_every == 0:
            save_ckpt()

    save_ckpt()
    final = out / "final_adapter"
    if not final.exists():
        policy.save_pretrained(str(final))
    try:
        run_eval(
            "final",
            args.final_eval_puzzles,
            args.final_eval_samples,
            args.final_eval_cap,
            lora,
            True,
            prefix_caps=[c for c in (4096, 8192, 12288) if c < args.final_eval_cap],
            chunk_cells=6,  # resumable across requeues
            until=deadline,
        )
    except TimeBudget as stop:
        print(f"time budget reached in final eval ({stop}); requeue resumes it", flush=True)
        raise SystemExit(3) from None
    save_ckpt()
    (out / "DONE").write_text(json.dumps(state, indent=2))
    print(f"DONE {json.dumps(state['evals'].get('final'))}", flush=True)


if __name__ == "__main__":
    main()
