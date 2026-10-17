"""Static uniform-data LoRA/GRPO starter. Adaptive orchestration is a next milestone."""

import argparse
import json
from pathlib import Path

from acg_rl.data import digest, read_tasks
from acg_rl.tasks import TaskConfig, parse_answer


def exact_reward(completions, answer, task_config, **kwargs):
    rewards = []
    for completion, target, config in zip(completions, answer, task_config, strict=True):
        text = completion[0]["content"] if isinstance(completion, list) else completion
        parsed = parse_answer(text, TaskConfig(**json.loads(config)))
        rewards.append(float(parsed == tuple(target)))
    return rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split, tasks = read_tasks(args.data)
    if split != "train":
        parser.error("Only the train split may be used for solver updates")
    if args.steps < 1 or (args.out.exists() and any(args.out.iterdir())):
        parser.error("Use positive steps and a fresh output directory")

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    # Render once so Qwen3 training and evaluation both disable thinking explicitly.
    dataset = Dataset.from_list(
        [
            {
                "prompt": tokenizer.apply_chat_template(
                    [{"role": "user", "content": task.prompt()}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
                "answer": list(task.answer),
                "task_config": task.config.key,
            }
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
        num_generations=4,
        max_prompt_length=1024,
        max_completion_length=256,
        learning_rate=1e-5,
        beta=0.04,
        logging_steps=1,
        save_steps=args.steps,
        report_to="none",
        gradient_checkpointing=True,
    )
    trainer = GRPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        reward_funcs=exact_reward,
        train_dataset=dataset,
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_config.json").write_text(
        json.dumps(
            {
                **vars(args),
                "data": str(args.data),
                "out": str(args.out),
                "dataset_sha256": digest(args.data),
                "selector": "uniform-static",
                "resolved_revision": getattr(model.config, "_commit_hash", None),
                "grpo_config": config.to_dict(),
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    trainer.train()
    trainer.save_model(str(args.out / "adapter"))
    tokenizer.save_pretrained(str(args.out / "adapter"))
    trainer.save_state()


if __name__ == "__main__":
    main()
