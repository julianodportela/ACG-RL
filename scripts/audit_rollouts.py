"""Audit 16 train-only prompts through the actual shared GRPO sampling method."""

import argparse
import json
import time
from pathlib import Path

from acg_rl.data import read_tasks
from acg_rl.training import (
    add_training_arguments,
    build_trainer,
    rollout_settings,
    select_audit_tasks,
    summarize_rollouts,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_training_arguments(parser)
    args = parser.parse_args()
    args.steps = 20  # Same GRPO configuration as the pilot; no updates in this tool.
    rollout_settings(args)
    split, tasks = read_tasks(args.data)
    selected = select_audit_tasks(split, tasks)
    if args.out.exists():
        parser.error("Use a fresh output directory")
    args.out.mkdir(parents=True)
    started = time.monotonic()
    trainer, _ = build_trainer(args, selected)
    trainer.model.train()
    # Four distinct prompts x four samples matches the pilot's generation batch.
    for start in range(0, len(selected), 4):
        inputs = [dict(trainer.train_dataset[i]) for i in range(start, start + 4) for _ in range(4)]
        trainer._generate_and_score_completions(inputs)
        print(f"Audited {start + 4}/16 prompts", flush=True)
    import torch

    rows = [json.loads(line) for line in (args.out / "rollouts.jsonl").read_text().splitlines()]
    summary = summarize_rollouts(rows)
    assert summary["groups"] == 16 and summary["completions"] == 64
    summary.update(
        elapsed_seconds=time.monotonic() - started,
        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
        optimizer_steps=trainer.state.global_step,
        mixed_group_gate=summary["group_counts"]["mixed"] >= 3,
        mixed_group_gate_rule="At least three distinct prompts with mixed binary rewards",
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
