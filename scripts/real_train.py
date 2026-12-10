"""On-policy RL on a real prompt pool with a prompt selector (resumable).

Per step: the selector picks prompts BEFORE generation -> vLLM samples a group per prompt with
the current adapter -> exact rewards -> selector update -> one policy-gradient step on groups with
mixed rewards -> adapter hot-swapped into vLLM. Every arm is compared at an equal budget of
sampled completion tokens. With --step-tokens every update also consumes (in expectation) the
same number of sampled tokens, so all arms make the same number of optimizer updates.
"""

import argparse
import gzip
import json
import os
import pickle
import platform
import random
import shutil
import tempfile
import time
from pathlib import Path


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--test", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", required=True, choices=["uniform", "blocked", "sec", "tsc", "static", "acg", "mopps", "gpsacq"])
    p.add_argument("--seed", type=int, default=0)
    # budget and batch
    p.add_argument("--token-budget", type=int, default=30_000_000)
    p.add_argument("--max-steps", type=int, default=100000)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--prompts-per-step", type=int, default=16)
    p.add_argument("--step-tokens", type=int, default=0, help="token-normalised steps (0 = fixed prompts)")
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--thinking", type=int, default=0)
    p.add_argument("--train-temperature", type=float, default=1.0)
    # optimisation
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--mixed-per-update", type=float, default=0.0,
                   help="split a step's mixed groups into round(n_mixed / this) optimizer updates (0 = one update)")
    p.add_argument("--loss-norm", default="token", choices=["token", "sample"],
                   help="token: sum of token log-probs over all trained tokens; sample: GRPO's per-rollout mean")
    p.add_argument("--overlong-penalty", type=float, default=0.0,
                   help="soft punishment of over-long rollouts: reward minus this x clip((len - start) / (cap - start), 0, 1); "
                        "groups whose shaped rewards differ are trained even when no rollout is correct (0 = off)")
    p.add_argument("--overlong-start", type=float, default=0.75, help="fraction of the cap where the punishment starts")
    p.add_argument("--overlong-after", type=int, default=0,
                   help="sampled training tokens after which the overlong punishment applies (0 = from the first step)")
    p.add_argument("--length-alpha", type=float, default=0.0,
                   help="group-relative length rescaling of the reward, r / (1 + a * len / group mean len); 0 = off")
    # selector
    p.add_argument("--attrs", default="", help="comma-separated attribute names used as features/cells")
    p.add_argument("--interactions", type=int, default=1)
    p.add_argument("--features", type=Path, help="base-model prompt features (.npy)")
    p.add_argument("--hid-k", type=int, default=0)
    p.add_argument("--base-pass", type=Path, help="pre-pass folder with solve counts (tsc/static)")
    p.add_argument("--static-weights", default="learn", help="static arm: learn | learn_cost | band:LO-HI (pre-pass solve counts)")
    p.add_argument("--gamma", type=float, default=2.0, help="sharpness of sampling on the index")
    p.add_argument("--kappa", type=float, default=1.0, help="token-cost exponent (0 = cost-blind)")
    p.add_argument("--alpha", type=float, default=1.0, help="exponent on expected learnability in the ACG index")
    p.add_argument("--gps-diversity", type=float, default=0.5, help="weight of the min-distance term (gpsacq)")
    p.add_argument("--top-frac", type=float, default=0.0, help="ACG: sample only among the best fraction by index")
    p.add_argument("--warmup-groups", type=int, default=0, help="ACG: uniform selection until this many groups are seen")
    p.add_argument("--headroom", type=float, default=0.0, help="ACG: exponent on (1 - p) in the index")
    p.add_argument("--floor", type=float, default=0.1)
    p.add_argument("--decay", type=float, default=0.995)
    p.add_argument("--own-decay", type=float, default=0.99)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--strength", type=float, default=0.0, help="prior pseudo-rollouts (0 = estimated online)")
    p.add_argument("--thompson", type=float, default=1.0)
    p.add_argument("--memory", type=int, default=1, help="use each prompt's own rollouts")
    p.add_argument("--max-visits", type=int, default=0)
    p.add_argument("--mopps-decay", type=float, default=1.0)
    p.add_argument("--cooldown", type=int, default=10)
    p.add_argument("--sec-alpha", type=float, default=0.5)
    p.add_argument("--sec-temperature", type=float, default=0.4)
    # evaluation
    p.add_argument("--eval-interval", type=int, default=5_000_000)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--final-samples", type=int, default=16)
    p.add_argument("--eval-temperature", type=float, default=0.6)
    p.add_argument("--eval-top-p", type=float, default=0.95)
    p.add_argument("--eval-top-k", type=int, default=0)
    # runtime
    p.add_argument("--vllm-mem", type=float, default=0.45)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--ckpt-every", type=int, default=10)
    p.add_argument("--max-seconds", type=float, default=47 * 3600)
    return p.parse_args()


def build_selector(args, rows):
    import numpy as np

    from acg_rl.real import select as S

    n = len(rows)
    names = [a for a in args.attrs.split(",") if a]
    cost_init = args.step_tokens / (args.prompts_per_step * args.group) if args.step_tokens else 600.0
    common = dict(seed=args.seed + 104729, cooldown=args.cooldown, cost_init=cost_init)
    if args.arm == "uniform":
        return S.Uniform(n, seed=args.seed + 104729, cost_init=cost_init), {}
    if args.arm == "blocked":  # uniform marginal, one attribute cell per step
        cells, labels = S.cells_from_attributes(rows, names)
        return S.Blocked(n, cells, seed=args.seed + 104729, cost_init=cost_init), dict(cells=labels)
    if args.arm == "mopps":
        return S.MoPPS(n, decay=args.mopps_decay, **common), {}
    if args.arm == "sec":
        cells, labels = S.cells_from_attributes(rows, names)
        return S.SEC(n, cells, alpha=args.sec_alpha, temperature=args.sec_temperature, **common), dict(cells=labels)
    if args.arm in ("tsc", "static"):
        counts = {}
        for chunk in sorted((args.base_pass / "chunks").glob("*.jsonl.gz")):
            with gzip.open(chunk, "rt") as f:
                for line in f:
                    r = json.loads(line)
                    counts[r["id"]] = (r["k"], r["n"], float(np.mean(r["tokens"])))
        k = np.array([counts[r["id"]][0] for r in rows])
        g = np.array([counts[r["id"]][1] for r in rows])
        cost = np.array([counts[r["id"]][2] for r in rows])
        if args.arm == "tsc":
            return S.TSC(n, k, **common), dict(bin_sizes=np.bincount(k, minlength=int(g.max()) + 1).tolist())
        p = k / g
        mode = args.static_weights
        if mode == "learn":  # plug-in learnability of the pre-pass
            return S.Static(n, p * (1 - p) + 1e-6, floor=args.floor, **common), {}
        if mode == "learn_cost":  # pre-pass learnability per pre-pass token
            return S.Static(n, (p * (1 - p) + 1e-6) / cost, floor=args.floor, **common), {}
        if mode.startswith("band:"):  # uniform over prompts whose pre-pass solve count lies in [lo, hi]
            lo, hi = (int(v) for v in mode[5:].split("-"))
            w = ((k >= lo) & (k <= hi)).astype(float)
            return S.Static(n, w, floor=0.0, **common), dict(band=[lo, hi], prompts=int(w.sum()))
        raise ValueError(f"unknown --static-weights {mode}")
    blocks, labels, scale = [], [], []
    X, lab, sc = S.attribute_features(rows, names, interactions=bool(args.interactions))
    blocks.append(X), labels.extend(lab), scale.extend(sc.tolist())
    if args.hid_k:
        feats = np.load(args.features)
        meta = json.loads(args.features.with_suffix(".json").read_text())
        if meta["ids"] != [r["id"] for r in rows]:
            raise ValueError("feature file does not match the pool")
        Z = S.hidden_features(feats, args.hid_k)
        blocks.append(Z), labels.extend(f"h{i}" for i in range(Z.shape[1])), scale.extend([1.0] * Z.shape[1])
    X = np.concatenate(blocks, axis=1)
    if args.arm == "gpsacq":
        if not args.hid_k:
            raise ValueError("gpsacq needs --features/--hid-k for its embedding distances")
        sel = S.GPSAcq(n, X, Z, diversity=args.gps_diversity, decay=args.decay, ridge=args.ridge,
                       ridge_scale=np.array(scale), strength=args.strength, **common)
        return sel, dict(features=len(labels))
    sel = S.ACG(n, X, gamma=args.gamma, kappa=args.kappa, alpha=args.alpha, floor=args.floor, decay=args.decay,
                own_decay=args.own_decay, ridge=args.ridge, ridge_scale=np.array(scale),
                strength=args.strength, thompson=args.thompson, memory=bool(args.memory),
                max_visits=args.max_visits, top_frac=args.top_frac, warmup=args.warmup_groups,
                headroom=args.headroom, **common)
    return sel, dict(features=len(labels), labels=labels[:400])


def main():
    args = parse()
    from acg_rl.v2.engine import slurm_deadline, use_local_compile_caches

    use_local_compile_caches()
    started = time.monotonic()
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
    ckpt, previous = out / "ckpt", out / "ckpt.previous"
    if not ckpt.exists() and previous.exists():
        previous.rename(ckpt)
    tmp_root = Path(tempfile.mkdtemp(prefix="adapters-", dir=os.environ.get("TMPDIR", "/tmp")))

    import numpy as np

    from acg_rl.real.data import assistant_prefix, load, pool_name, render
    from acg_rl.real.evaluate import evaluate, summarize
    from acg_rl.real.grade import VERSION as GRADE_VERSION
    from acg_rl.real.grade import grade, outcome

    rows = load(args.pool)
    dev_rows = load(args.dev)
    test_sets = {pool_name(p): load(p) for p in args.test}
    selector, sel_info = build_selector(args, rows)
    state = dict(step=0, tokens=0, prompt_tokens=0, samples=0, trained_tokens=0, groups=0,
                 mixed_groups=0, evals={})

    from transformers import AutoTokenizer

    from acg_rl.v2.engine import generate, lora_request, make_llm, sampling_params, stop_ids

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    stops = stop_ids(tokenizer)
    llm = make_llm(args.model, args.revision, max_model_len=2048 + args.cap + 16,
                   gpu_memory_utilization=args.vllm_mem, enable_lora=True, max_lora_rank=args.lora_r,
                   seed=args.seed, max_num_seqs=args.max_num_seqs)

    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from acg_rl.real.step import train_step
    from acg_rl.v2.policy import group_advantages, load_policy

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = load_policy(args.model, args.revision, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)

    logs = ("train_log.jsonl", "groups.jsonl")
    resuming = (ckpt / "state.json").exists()
    if resuming:
        set_peft_model_state_dict(policy, load_file(str(ckpt / "adapter" / "adapter_model.safetensors")))
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu"))
        state = json.loads((ckpt / "state.json").read_text())
        with (ckpt / "selector.pkl").open("rb") as handle:
            saved = pickle.load(handle)
        selector.load_state_dict(saved["selector"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        for name, end in state["log_offsets"].items():
            path = out / name
            if path.exists():
                with path.open("r+b") as fh:
                    fh.truncate(end)
        print(f"resumed at step {state['step']} tokens {state['tokens']}", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(dict(
            vars(args), grade=GRADE_VERSION, pool_size=len(rows), selector=sel_info,
            host=platform.node(), job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__,
            gpu=torch.cuda.get_device_name()), indent=2, default=str))

    def save_adapter(step):
        path = tmp_root / f"step_{step:06d}"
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
        with (stage / "selector.pkl").open("wb") as handle:
            pickle.dump(dict(selector=selector.state_dict(), python_rng=random.getstate(),
                             torch_rng=torch.get_rng_state()), handle)
        state["log_offsets"] = {n: (out / n).stat().st_size if (out / n).exists() else 0 for n in logs}
        (stage / "state.json").write_text(json.dumps(state))
        shutil.rmtree(previous, ignore_errors=True)
        if ckpt.exists():
            os.replace(ckpt, previous)
        os.replace(stage, ckpt)
        shutil.rmtree(previous, ignore_errors=True)

    gpu_name = torch.cuda.get_device_name()
    process_start = time.time()

    def guess_eval_rate():
        """Seconds per evaluation completion: measured on this GPU type if ever, else the slowest seen."""
        rates = state.setdefault("eval_rate", {})
        if gpu_name in rates:
            return rates[gpu_name]
        seen = list(rates.values()) + [e["seconds"] / max(1, e["problems"] * e["samples"])
                                       for e in state["evals"].values() if e.get("seconds")]
        return max(seen, default=1.0)

    def run_eval(label, name, items, samples, lora):
        """Per-problem solve counts and answers on a held-out set, chunked to fit the time left.

        Written once and skipped when present. When the next chunk does not fit before the deadline the
        run checkpoints and exits 3 (requeue; finished chunks are kept); exit 4 when not even one chunk
        fits a fresh allocation, so a run cannot requeue forever.
        """
        target = out / "eval" / label / f"{name}.jsonl.gz"
        key = f"{label}/{name}"
        if target.exists() and key in state["evals"]:
            return state["evals"][key]
        t0 = time.monotonic()
        rate = dict(sec=guess_eval_rate())
        recs = evaluate(llm, tokenizer, items, samples=samples, cap=args.cap, temperature=args.eval_temperature,
                        top_p=args.eval_top_p, top_k=args.eval_top_k, thinking=args.thinking, stops=stops,
                        lora=lora, target=target, deadline=deadline, rate=rate)
        if "measured" in rate:
            state["eval_rate"][gpu_name] = rate["measured"]
        if recs is None:
            save_ckpt()
            if rate["chunks"] == 0 and time.time() - process_start < 1200:
                print(f"{key}: not even one evaluation chunk fits this allocation; stopping without requeue", flush=True)
                raise SystemExit(4)
            print(f"{key}: time budget reached during evaluation; checkpoint saved for requeue", flush=True)
            raise SystemExit(3)
        result = dict(summarize(recs, args.cap), training_tokens=state["tokens"], step=state["step"],
                      seconds=round(time.monotonic() - t0, 1), grade=GRADE_VERSION, gpu=gpu_name)
        state["evals"][key] = result
        print(f"EVAL {key}: {json.dumps(result)}", flush=True)
        return result

    lora = save_adapter(state["step"]) if state["step"] > 0 else None
    train_params = sampling_params(n=args.group, max_tokens=args.cap, temperature=args.train_temperature,
                                   top_p=1.0, top_k=0, stop_token_ids=stops)
    print(f"ready in {time.monotonic() - started:.0f}s; arm={args.arm} pool={len(rows)} {json.dumps({k: v for k, v in sel_info.items() if k != 'labels'})}", flush=True)
    run_eval("tokens_0", "dev", dev_rows, args.eval_samples, None)

    step_seconds = []
    while state["step"] < args.max_steps and state["tokens"] < args.token_budget:
        if args.eval_interval:
            milestone = state["tokens"] // args.eval_interval * args.eval_interval
            label = f"tokens_{milestone}"
            if milestone and f"{label}/dev" not in state["evals"]:
                save_ckpt()
                run_eval(label, "dev", dev_rows, args.eval_samples, lora)
                save_ckpt()
        if time.time() + 1.5 * max(step_seconds[-5:], default=600.0) + 120 > deadline:
            save_ckpt()
            print("time budget reached; checkpoint saved for requeue", flush=True)
            raise SystemExit(3)
        step = state["step"] + 1
        t0 = time.monotonic()
        idx = selector.select(prompts=args.prompts_per_step, budget_tokens=args.step_tokens, group=args.group)
        idx = [int(i) for i in idx]
        diag_before = selector.snapshot()
        batch_rows = [rows[i] for i in idx]
        prompts = [render(r, tokenizer, args.thinking) for r in batch_rows]
        generated = generate(llm, prompts, train_params, lora)
        t_gen = time.monotonic() - t0

        items, ks, mean_tokens, group_records, group_items = [], [], [], [], []
        kinds = {"correct": 0, "wrong": 0, "capped": 0, "invalid": 0}
        step_tokens = step_prompt_tokens = mixed = trained_groups = 0
        for i, r, prompt, item in zip(idx, batch_rows, prompts, generated, strict=True):
            prefix = assistant_prefix(prompt)
            rewards, scored = [], []
            for token_ids, text, finished in item["completions"]:
                res = grade(prefix + text, r["a"], r["kind"], finished, bool(args.thinking), question=r["q"])
                kinds[outcome(res)] += 1
                rewards.append(res["reward"])
                scored.append((token_ids, finished))
            lens = [len(t) for t, _ in scored]
            step_tokens += sum(lens)
            step_prompt_tokens += len(item["prompt_token_ids"]) * len(lens)
            k = int(sum(rewards))
            ks.append(k)
            mean_tokens.append(sum(lens) / len(lens))
            group_records.append(dict(step=step, i=i, k=k, n=len(rewards), tok=lens, ok=[int(x) for x in rewards]))
            is_mixed = 0 < k < len(rewards)
            mixed += int(is_mixed)
            shaped = rewards
            if args.length_alpha > 0 and is_mixed:  # shorter correct completions earn more, relative to the group
                mean_len = max(1.0, sum(lens) / len(lens))
                shaped = [x / (1.0 + args.length_alpha * n_tok / mean_len) for x, n_tok in zip(shaped, lens)]
            # rollouts that run into the cap are worse than ones that conclude (optionally only after a token count)
            if args.overlong_penalty > 0 and state["tokens"] >= args.overlong_after:
                lo = args.overlong_start * args.cap
                shaped = [x - args.overlong_penalty * min(1.0, max(0.0, (n_tok - lo) / max(1.0, args.cap - lo)))
                          for x, n_tok in zip(shaped, lens)]
            if is_mixed or max(shaped) - min(shaped) > 1e-9:
                trained_groups += 1
                this_group = []
                for (token_ids, finished), adv in zip(scored, group_advantages(shaped), strict=True):
                    completion = list(token_ids)
                    if finished and (not completion or completion[-1] not in stops):
                        completion.append(stops[0])
                    this_group.append((item["prompt_token_ids"], completion, adv))
                items.extend(this_group)
                group_items.append(this_group)
        selector.update(idx, ks, args.group, mean_tokens)

        t1 = time.monotonic()
        n_updates = 1
        if args.mixed_per_update > 0 and group_items:  # one update per that many correctness-mixed groups
            n_updates = min(len(group_items), max(1, int(round(mixed / args.mixed_per_update))))
        if n_updates == 1:
            stats = train_step(policy, optimizer, items, norm=args.loss_norm)
        else:  # equal-size minibatches of whole groups, one optimizer update each
            order = list(range(len(group_items)))
            random.shuffle(order)
            parts = [train_step(policy, optimizer, [x for g in order[u::n_updates] for x in group_items[g]],
                                norm=args.loss_norm)
                     for u in range(n_updates)]
            tt = sum(q["trained_tokens"] for q in parts)
            stats = dict(loss=sum(q["loss"] for q in parts) / n_updates,
                         grad_norm=sum(q["grad_norm"] for q in parts) / n_updates,
                         trained_tokens=tt, trained_samples=sum(q["trained_samples"] for q in parts),
                         logp_tok=sum(q["logp_tok"] * q["trained_tokens"] for q in parts) / max(1, tt))
        stats["updates"] = n_updates if items else 0
        state["updates"] = state.get("updates", 0) + stats["updates"]
        t_train = time.monotonic() - t1
        n = sum(kinds.values())
        state["step"] = step
        state["tokens"] += step_tokens
        state["prompt_tokens"] += step_prompt_tokens
        state["samples"] += n
        state["trained_tokens"] += stats["trained_tokens"]
        state["groups"] += len(idx)
        state["mixed_groups"] += mixed
        lora = save_adapter(step)

        with (out / "groups.jsonl").open("a") as f:
            for rec in group_records:
                f.write(json.dumps(rec) + "\n")
        p_obs = np.array(ks) / args.group
        record = dict(
            step=step, elapsed=round(time.monotonic() - started, 1), gen_seconds=round(t_gen, 1),
            train_seconds=round(t_train, 1), tokens=state["tokens"], step_tokens=step_tokens,
            prompts=len(idx), mean_len=step_tokens / n, reward=kinds["correct"] / n,
            capped=kinds["capped"] / n, invalid=kinds["invalid"] / n, mixed=mixed, trained_groups=trained_groups,
            learnability=float(np.mean(p_obs * (1 - p_obs))),
            **stats, sel=diag_before, sel_after=selector.snapshot(),
        )
        with (out / "train_log.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"step {step} tok={state['tokens'] / 1e6:.2f}M P={len(idx)} reward={kinds['correct'] / n:.3f} "
              f"mixed={mixed}/{len(idx)} trg={trained_groups} len={step_tokens / n:.0f} capped={kinds['capped'] / n:.3f} "
              f"gen={t_gen:.0f}s train={t_train:.0f}s gn={stats['grad_norm']:.3f} lp={stats.get('logp_tok', 0.0):.3f} upd={stats['updates']} "
              f"{json.dumps(selector.snapshot())[:160]}",
              flush=True)
        step_seconds.append(time.monotonic() - t0)
        if step % args.ckpt_every == 0:
            save_ckpt()

    save_ckpt()
    final = out / "final_adapter"
    if not final.exists():
        stage = out / "final_adapter.tmp"
        shutil.rmtree(stage, ignore_errors=True)
        policy.save_pretrained(str(stage))
        stage.rename(final)
    run_eval("final", "dev", dev_rows, args.final_samples, lora)
    save_ckpt()
    for name, items in test_sets.items():
        run_eval("final", name, items, args.final_samples, lora)
        save_ckpt()
    done = out / "DONE.tmp"
    done.write_text(json.dumps(state, indent=2))
    done.replace(out / "DONE")
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"DONE {json.dumps({k: v['acc'] for k, v in state['evals'].items() if k.startswith('final')})}", flush=True)


if __name__ == "__main__":
    main()
