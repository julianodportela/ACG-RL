"""Shared GRPO protocol and rollout accounting; heavy imports stay optional."""

import copy
import importlib.metadata
import json
import os
import platform
import subprocess
from collections import Counter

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


def rollout_settings(args):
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


def build_trainer(args, tasks):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("GRPO and rollout audits require an allocated GPU")
    torch.backends.cuda.enable_cudnn_sdp(False)
    settings = rollout_settings(args)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    dataset = Dataset.from_list(
        [
            dict(
                prompt=tokenizer.apply_chat_template(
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
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype="auto"
    )
    config = GRPOConfig(
        output_dir=str(args.out),
        max_steps=args.steps,
        seed=args.seed,
        data_seed=args.seed,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        generation_batch_size=16,
        max_prompt_length=1024,
        learning_rate=1e-5,
        beta=0.04,
        logging_steps=1,
        save_steps=args.steps,
        report_to="none",
        gradient_checkpointing=True,
        disable_dropout=True,
        remove_unused_columns=False,
        mask_truncated_completions=False,
        **settings,
    )

    class AuditedGRPOTrainer(GRPOTrainer):
        rollout_calls = 0
        optimizer_prompt_tokens = 0
        optimizer_completion_tokens = 0

        def _generate_and_score_completions(self, inputs):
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
            mask = result["completion_mask"].detach().cpu().tolist()
            lengths = result["prompt_mask"].sum(1).detach().cpu().tolist()
            advantages = result["advantages"].detach().cpu().tolist()
            with (args.out / "rollouts.jsonl").open("a") as stream:
                for i, row in enumerate(inputs):
                    tokens = [token for token, keep in zip(ids[i], mask[i], strict=True) if keep]
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    score = exact_reward([text], [row["answer"]], [row["task_config"]])[0]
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
                    stream.write(json.dumps(record) + "\n")
            self.rollout_calls += 1
            return result

        def _compute_loss(self, model, inputs):
            self.optimizer_prompt_tokens += int(inputs["prompt_mask"].sum().item())
            self.optimizer_completion_tokens += int(inputs["completion_mask"].sum().item())
            return super()._compute_loss(model, inputs)

    trainer = AuditedGRPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        reward_funcs=exact_reward,
        train_dataset=dataset,
        peft_config=LoraConfig(
            revision=args.revision,
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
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
        task_ids=[task.id for task in tasks],
        selector="uniform-static",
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
    (args.out / "run_config.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    return trainer, tokenizer
