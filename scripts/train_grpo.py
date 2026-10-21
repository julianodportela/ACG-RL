"""Static uniform LoRA/GRPO pilot with shared sampling and rollout accounting."""

import argparse
import json
import time
from pathlib import Path

from acg_rl.data import read_tasks
from acg_rl.training import (
    add_training_arguments,
    build_trainer,
    rollout_settings,
    summarize_rollouts,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    add_training_arguments(parser)
    args = parser.parse_args()
    split, tasks = read_tasks(args.data)
    if split != "train":
        parser.error("Only the train split may be used for solver updates")
    rollout_settings(args)
    if args.steps < 1 or args.out.exists():
        parser.error("Use positive steps and a fresh output directory")
    args.out.mkdir(parents=True)
    started = time.monotonic()
    trainer, tokenizer = build_trainer(args, tasks)
    trainer.train()
    trainer.save_model(str(args.out / "adapter"))
    tokenizer.save_pretrained(str(args.out / "adapter"))
    trainer.save_state()
    import torch

    rows = [json.loads(line) for line in (args.out / "rollouts.jsonl").read_text().splitlines()]
    summary = summarize_rollouts(rows)
    cost = trainer.token_budget.final_summary()
    if summary["sampled_completion_tokens"] != cost["sampled_completion_tokens"]:
        raise RuntimeError("Rollout journal and sampled token ledger disagree")
    summary.update(
        **cost,
        elapsed_seconds=time.monotonic() - started,
        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
        log_history=trainer.state.log_history,
    )
    summary["task_exposures"] = {
        task.id: sum(r["task_id"] == task.id for r in rows) // 4 for task in tasks
    }
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
