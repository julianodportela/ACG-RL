"""Shared GRPO protocol and rollout accounting; heavy imports stay optional."""

import copy
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path

from acg_rl.budget import TokenBudget, generated_tokens
from acg_rl.data import digest
from acg_rl.tasks import TaskConfig, parse_answer


def add_training_arguments(parser):
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-completion-length", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0, help="Zero disables top-k filtering")
    parser.add_argument("--target-completion-tokens", type=int)
    parser.add_argument("--lr-scheduler-type", choices=["linear", "constant"], default="linear")
    parser.add_argument(
        "--mask-truncated-completions",
        action="store_true",
        help="Exclude completions truncated at the cap from the loss (they still fail at eval)",
    )
    parser.add_argument(
        "--train-micro-batch-size",
        type=int,
        default=4,
        help="Per-forward batch in the loss pass; the effective batch stays the "
        "16-completion generation batch via gradient accumulation. Lower it to fit "
        "long completions in GPU memory. Note: under TRL's default bnpo loss the "
        "token normalization denominator is per micro-batch, so changing this also "
        "changes gradient weighting — keep the default when run-to-run parity matters",
    )


def rollout_settings(args):
    TokenBudget(args.target_completion_tokens)
    if args.max_completion_length < 1 or args.temperature <= 0:
        raise ValueError("Completion length and temperature must be positive")
    if not 0 < args.top_p <= 1 or args.top_k < 0:
        raise ValueError("top_p must be in (0, 1]; top_k must be nonnegative")
    return dict(
        max_completion_length=args.max_completion_length,
        num_generations=4,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=None,
        repetition_penalty=1.0,
    )


def exact_reward(completions, answer, task_config, **kwargs):
    rewards = []
    for completion, target, config in zip(completions, answer, task_config, strict=True):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        parsed = parse_answer(text, TaskConfig(**json.loads(config)))
        rewards.append(float(parsed == tuple(target)))
    return rewards


def select_audit_tasks(split, tasks):
    if split != "train":
        raise ValueError("Rollout audits must use the train split")
    groups = []
    for symbols, repeats in [(3, True), (4, False)]:
        config = TaskConfig(length=2, symbols=symbols, repeats=repeats, max_clues=6)
        selected = [task for task in tasks if task.config == config]
        if len(selected) != 8:
            raise ValueError(f"Expected exactly eight training tasks for {config.key}")
        groups.extend(selected)
    return groups


def summarize_rollouts(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["group_id"], []).append(row)
    counts = Counter()
    configs = {}
    for group in grouped.values():
        if len(group) != 4 or len({r["task_id"] for r in group}) != 1:
            raise ValueError("Each rollout group must have four completions of one prompt")
        rewards = [r["reward"] for r in group]
        if any(r not in (0, 1) for r in rewards):
            raise ValueError("Expected binary exact rewards")
        category = (
            "all_wrong" if sum(rewards) == 0 else "all_correct" if sum(rewards) == 4 else "mixed"
        )
        counts[category] += 1
        configs.setdefault(group[0]["config_key"], Counter())[category] += 1
    return dict(
        groups=len(grouped),
        completions=len(rows),
        correct=int(sum(r["reward"] for r in rows)),
        group_counts={key: counts[key] for key in ("all_wrong", "all_correct", "mixed")},
        by_config={key: dict(value) for key, value in configs.items()},
        prompt_tokens=sum(r["input_tokens"] for r in rows),
        sampled_completion_tokens=sum(r["output_tokens"] for r in rows),
        format_valid=sum(r["format_valid"] for r in rows),
        token_limit_hits=sum(r["token_limit_hit"] for r in rows),
        nonzero_advantages=sum(abs(r["advantage"]) > 1e-8 for r in rows),
    )


def training_examples(tasks, tokenizer, protocol=None):
    return [
        dict(
            prompt=protocol.render(task, tokenizer)
            if protocol
            else tokenizer.apply_chat_template(
                [{"role": "user", "content": task.prompt()}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            answer=list(task.answer),
            task_config=task.config.key,
            task_id=task.id,
        )
        for task in tasks
    ]


def online_training_examples(inputs, task_source, tokenizer, protocol=None):
    """Replace loader placeholders only when TRL requests a new generation batch."""
    if not inputs or len(inputs) % 4:
        raise ValueError("Online generation requires complete four-sample groups")
    fresh = task_source(len(inputs) // 4)
    if len(fresh) * 4 != len(inputs):
        raise ValueError("Online task source returned the wrong batch size")
    examples = training_examples(fresh, tokenizer, protocol)
    if protocol is not None:
        for example in examples:
            if len(tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]) > 1024:
                raise ValueError("Training prompt would be truncated")
    return [row for row in examples for _ in range(4)]


def build_trainer(args, tasks, task_source=None, protocol=None, resume=None):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("GRPO and rollout audits require an allocated GPU")
    torch.backends.cuda.enable_cudnn_sdp(False)
    settings = rollout_settings(args)
    if protocol is not None:
        for key in ("temperature", "top_p", "top_k", "max_completion_length"):
            if settings[key] != getattr(protocol, key):
                raise ValueError(f"Training settings disagree with the response protocol: {key}")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    examples = training_examples(tasks, tokenizer, protocol)
    if protocol is not None:
        for example in examples:
            if len(tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]) > 1024:
                raise ValueError("Training prompt would be truncated")
        from acg_rl.protocol import protocol_reward

        reward_function = protocol_reward(protocol)
    else:
        reward_function = exact_reward
    dataset = Dataset.from_list(examples)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype="auto"
    )
    micro_batch = getattr(args, "train_micro_batch_size", 4)
    generation_batch = 16
    if micro_batch < 1 or generation_batch % micro_batch:
        raise ValueError("--train-micro-batch-size must divide the 16-completion generation batch")
    config = GRPOConfig(
        output_dir=str(args.out),
        max_steps=args.steps,
        seed=args.seed,
        data_seed=args.seed,
        per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=generation_batch // micro_batch,
        generation_batch_size=generation_batch,
        max_prompt_length=1024,
        learning_rate=1e-5,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=0,
        warmup_ratio=0.0,
        beta=0.04,
        logging_steps=1,
        save_steps=args.steps,
        report_to="none",
        gradient_checkpointing=True,
        disable_dropout=True,
        remove_unused_columns=False,
        mask_truncated_completions=getattr(args, "mask_truncated_completions", False),
        num_iterations=1,
        **settings,
    )
    budget = resume.budget if resume is not None else TokenBudget(args.target_completion_tokens)

    def event(name, **values):
        if protocol is not None:
            with (args.out / "phase_events.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(dict(event=name, monotonic=time.monotonic(), **values)) + "\n"
                )

    class BudgetCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            record = budget.finish_step(state.global_step)
            with (Path(args.output_dir) / "cost_journal.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            if budget.reached:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}" / "cost_state.json"
            path.write_text(json.dumps(budget.snapshot(), indent=2) + "\n")

        def on_log(self, args, state, control, logs=None, **kwargs):
            for key in ("loss", "grad_norm"):
                if key in (logs or {}) and not math.isfinite(logs[key]):
                    raise RuntimeError(f"Non-finite {key} at optimizer step {state.global_step}")

    class AuditedGRPOTrainer(GRPOTrainer):
        rollout_calls = 0

        def _load_rng_state(self, checkpoint):
            super()._load_rng_state(checkpoint)
            if resume is not None:
                from acg_rl.pilot_resume import mark_rng_restored

                mark_rng_restored(self, args.out)

        def _generate_and_score_completions(self, inputs):
            if resume is not None and not self.resume_batch_verified:
                from acg_rl.pilot_resume import verify_resume_batch

                verify_resume_batch(self, inputs, args.out)
            event("training_generation_start", step=self.state.global_step, responses=len(inputs))
            if task_source is not None:
                inputs = online_training_examples(inputs, task_source, tokenizer, protocol)
            for start in range(0, len(inputs), 4):
                group = inputs[start : start + 4]
                if len(group) != 4 or len({row["task_id"] for row in group}) != 1:
                    raise ValueError("GRPO must preserve four-sample prompt groups")
            # No gradients are used during generation. Temporarily disable checkpointing
            # so Qwen's training mode does not disable its generation KV cache.
            checkpointing = self.model.is_gradient_checkpointing
            if checkpointing:
                self.model.gradient_checkpointing_disable()
            try:
                result = super()._generate_and_score_completions(inputs)
            finally:
                if checkpointing:
                    self.model.gradient_checkpointing_enable()
            ids = result["completion_ids"].detach().cpu().tolist()
            lengths = result["prompt_mask"].sum(1).detach().cpu().tolist()
            advantages = result["advantages"].detach().cpu().tolist()
            records = []
            with (args.out / "rollouts.jsonl").open("a") as stream:
                for i, row in enumerate(inputs):
                    tokens = generated_tokens(ids[i], tokenizer.eos_token_id)
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    score = reward_function([text], [row["answer"]], [row["task_config"]])[0]
                    record = dict(
                        group_id=f"{self.rollout_calls}:{i // 4}",
                        sample_index=i % 4,
                        optimizer_step=self.state.global_step,
                        task_id=row["task_id"],
                        config_key=row["task_config"],
                        prompt=row["prompt"],
                        answer=row["answer"],
                        text=text,
                        completion_ids=tokens,
                        input_tokens=lengths[i],
                        output_tokens=len(tokens),
                        reward=score,
                        format_valid=parse_answer(
                            text, TaskConfig(**json.loads(row["task_config"]))
                        )
                        is not None,
                        eos_observed=tokenizer.eos_token_id in tokens,
                        token_limit_hit=len(tokens) == settings["max_completion_length"],
                        advantage=advantages[i],
                    )
                    if protocol is not None:
                        record.update(
                            protocol.score(
                                text, row["answer"], TaskConfig(**json.loads(row["task_config"]))
                            )
                        )
                    records.append(record)
                sample_ids = budget.record_generation(records)
                for sample_id, record in zip(sample_ids, records, strict=True):
                    stream.write(json.dumps({**record, "rollout_id": sample_id}) + "\n")
            if protocol is not None:
                from acg_rl.protocol import validate_advantages

                validate_advantages(records)
            result["acg_rollout_ids"] = torch.tensor(
                sample_ids, device=result["completion_ids"].device
            )
            self.rollout_calls += 1
            event(
                "training_generation_complete",
                step=self.state.global_step,
                tokens=sum(r["output_tokens"] for r in records),
            )
            return result

        def _compute_loss(self, model, inputs):
            loss = super()._compute_loss(model, inputs)
            if not torch.isfinite(loss).all():
                raise RuntimeError("Non-finite GRPO loss")
            # Charge generated lengths, not mask sums: with
            # mask_truncated_completions the loss mask is shorter than what
            # was sampled, but the sampled cost still counts.
            ids = inputs["acg_rollout_ids"].detach().cpu().tolist()
            budget.record_consumption(
                ids,
                int(inputs["prompt_mask"].sum().item()),
                sum(budget.generated[i][1] for i in ids),
            )
            return loss

    trainer = AuditedGRPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        reward_funcs=reward_function,
        train_dataset=dataset,
        callbacks=[BudgetCallback()],
        peft_config=LoraConfig(
            revision=args.revision,
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    trainer.token_budget = budget
    if resume is not None:
        from acg_rl.pilot_resume import configure_trainer_resume

        configure_trainer_resume(trainer, resume)
    if trainer.accelerator.num_processes != 1:
        raise ValueError("This audited starter supports single-GPU runs only")
    # Transformers 4.57 otherwise replaces global-default-valued TRL settings
    # (temperature=1, top_p=1) with Qwen's model defaults (0.6, 0.95).
    if trainer.generation_config.bos_token_id is None:
        trainer.generation_config.bos_token_id = model.generation_config.bos_token_id
    trainer.model.generation_config = copy.deepcopy(trainer.generation_config)
    trainer.model.get_base_model().generation_config = copy.deepcopy(trainer.generation_config)
    effective_generation, _ = trainer.model._prepare_generation_config(trainer.generation_config)
    for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
        if getattr(effective_generation, key) != settings[key]:
            raise RuntimeError(f"Effective sampling configuration changed: {key}")
    if effective_generation.max_new_tokens != settings["max_completion_length"]:
        raise RuntimeError("Effective completion cap changed")
    metadata = dict(
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        dataset_sha256=digest(args.data),
        task_ids=[task.id for task in tasks] if task_source is None else [],
        online_task_source=task_source is not None,
        selector="uniform-static" if task_source is None else "adaptive-controller",
        target_completion_tokens=args.target_completion_tokens,
        lr_scheduler_type=args.lr_scheduler_type,
        model=args.model,
        resolved_revision=getattr(model.config, "_commit_hash", None),
        prompt_version="original",
        enable_thinking=False,
        do_sample=True,
        seed=args.seed,
        sampling=settings,
        generation_config=trainer.generation_config.to_dict(),
        effective_generation_config=effective_generation.to_dict(),
        grpo_config=config.to_dict(),
        dropout_disabled=True,
        cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
        generation_checkpointing_temporarily_disabled=True,
        job_id=os.environ.get("SLURM_JOB_ID"),
        gpu=torch.cuda.get_device_name(),
        hostname=platform.node(),
        python=platform.python_version(),
        packages={
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "accelerate", "trl", "peft", "datasets")
        },
    )
    if protocol is not None:
        from dataclasses import asdict

        metadata.update(
            protocol=asdict(protocol),
            protocol_sha256=protocol.sha256,
            prompt_version=protocol.version,
            enable_thinking=protocol.enable_thinking,
            allocator_config=os.environ.get("PYTORCH_ALLOC_CONF"),
            dtype=str(next(trainer.model.parameters()).dtype),
            cuda=torch.version.cuda,
            device_capability=list(torch.cuda.get_device_capability()),
            flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
            mem_efficient_sdp_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math_sdp_enabled=torch.backends.cuda.math_sdp_enabled(),
        )
    (args.out / "run_config.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    return trainer, tokenizer
