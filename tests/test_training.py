import argparse
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from acg_rl.evaluation import evaluate, learning_value, oracle
from acg_rl.tasks import TaskConfig, generate
from acg_rl.training import (
    add_training_arguments,
    exact_reward,
    rollout_settings,
    select_audit_tasks,
    summarize_rollouts,
)


def test_training_budget_is_shared_and_configurable():
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    assert rollout_settings(parser.parse_args([]))["max_completion_length"] == 2048
    args = parser.parse_args(["--max-completion-length", "4096", "--temperature", "0.7"])
    assert rollout_settings(args)["max_completion_length"] == 4096
    assert rollout_settings(args)["temperature"] == 0.7
    with pytest.raises(ValueError):
        rollout_settings(parser.parse_args(["--max-completion-length", "0"]))
    args = parser.parse_args(
        ["--target-completion-tokens", "400000", "--lr-scheduler-type", "constant"]
    )
    assert args.target_completion_tokens == 400000
    assert args.lr_scheduler_type == "constant"
    assert args.mask_truncated_completions is False
    assert parser.parse_args(["--mask-truncated-completions"]).mask_truncated_completions is True
    with pytest.raises(ValueError):
        rollout_settings(parser.parse_args(["--target-completion-tokens", "0"]))
    assert parser.parse_args([]).train_micro_batch_size == 4
    assert parser.parse_args(["--train-micro-batch-size", "1"]).train_micro_batch_size == 1


def test_audit_selects_only_train_puzzles_from_requested_configs():
    configs = [
        TaskConfig(length=2, symbols=3, repeats=True, max_clues=6),
        TaskConfig(length=2, symbols=4, repeats=False, max_clues=6),
    ]
    tasks = [
        SimpleNamespace(config=c, id=f"{j}:{i}") for j, c in enumerate(configs) for i in range(8)
    ]
    irrelevant = SimpleNamespace(config=replace(configs[0], overlap=0.5), id="other")
    assert select_audit_tasks("train", tasks + [irrelevant]) == tasks
    for split in ("hard_dev", "test_id", "test_ood"):
        with pytest.raises(ValueError, match="train"):
            select_audit_tasks(split, tasks)
    with pytest.raises(ValueError, match="eight"):
        select_audit_tasks("train", tasks[:-1])


def test_rollout_summary_distinguishes_relative_reward_signal():
    rows = []
    for group, rewards in enumerate([[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]]):
        for reward in rewards:
            rows.append(
                dict(
                    group_id=str(group),
                    task_id=str(group),
                    config_key="c",
                    reward=reward,
                    input_tokens=10,
                    output_tokens=20,
                    format_valid=True,
                    token_limit_hit=False,
                    advantage=reward - 0.5 if group == 2 else 0,
                )
            )
    summary = summarize_rollouts(rows)
    assert summary["group_counts"] == dict(all_wrong=1, all_correct=1, mixed=1)
    assert summary["nonzero_advantages"] == 4
    assert summary["sampled_completion_tokens"] == 240
    with pytest.raises(ValueError, match="four completions"):
        summarize_rollouts(rows[:-1])
    rows[-1]["task_id"] = "different"
    with pytest.raises(ValueError, match="one prompt"):
        summarize_rollouts(rows)


def test_training_reward_matches_strict_verifier():
    task = generate(TaskConfig(length=2, symbols=3, max_clues=6), 42)
    correct = oracle(task).text
    assert exact_reward([correct], [task.answer], [task.config.key]) == [1.0]
    assert exact_reward([correct + correct], [task.answer], [task.config.key]) == [0.0]
    assert exact_reward([[{"content": correct}]], [task.answer], [task.config.key]) == [1.0]


def test_prompt_ablation_preserves_task_identity_and_changes_only_example(tmp_path):
    task = generate(TaskConfig(length=2, symbols=3, max_clues=6), 42)
    original = task.to_dict()
    matched = task.prompt("length-matched-v1")
    assert matched == task.prompt().replace("<answer>0 1 2</answer>", "<answer>0 1</answer>")
    assert task.to_dict() == original
    task3 = generate(TaskConfig(), 42)
    assert task3.prompt("length-matched-v1") == task3.prompt()
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(dict(split="hard_dev", **original)) + "\n")
    report = evaluate(path, oracle)
    with pytest.raises(ValueError, match="prompt_version"):
        learning_value(report, {**report, "metadata": {"prompt_version": "length-matched-v1"}}, 100)
    with pytest.raises(ValueError, match="cudnn_sdp_enabled"):
        learning_value(report, {**report, "metadata": {"cudnn_sdp_enabled": False}}, 100)
