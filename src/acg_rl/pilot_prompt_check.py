"""Paired prompt ablation for the duplicate thinking boundary seen in preflight."""

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, replace

from acg_rl.protocol import SolverProtocol
from acg_rl.tasks import TaskConfig
from acg_rl.viability import matrix_prompt

NATIVE_SUFFIX = "\nPut only the tagged code in your final response."


class NativeAnswerProtocol(SolverProtocol):
    @property
    def sha256(self):
        payload = f"{super().sha256}:native-final-answer-v1:{NATIVE_SUFFIX}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def prompt(self, task, condition="clues"):
        return matrix_prompt(task, condition, "worked-feedback-v1") + NATIVE_SUFFIX


def prompt_arms(protocol):
    control = replace(protocol, evaluation_samples=4)
    return {
        "explicit-thinking-tags": control,
        "native-thinking-tags": NativeAnswerProtocol(**asdict(control)),
    }


def prompt_diagnostics(rows, scorer):
    """Count strict rewards and diagnose a redundant close without changing rewards."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["task_id"]].append(row)
    if any(sorted(r["sample_index"] for r in group) != list(range(4)) for group in groups.values()):
        raise ValueError("Expected four samples of each evaluated puzzle")

    def duplicate_close(row):
        return row["text"].count("</think>") > 1

    def correct_with_redundant_close(row):
        if not duplicate_close(row) or row["reward"]:
            return False
        text = re.sub(r"(</think>)(?:\s*</think>)+(?=\s*<answer>)", r"\1", row["text"])
        config = TaskConfig(**json.loads(row["config_key"]))
        return bool(scorer.score(text, row["answer"], config)["reward"])

    def valid_wrong(group):
        return any(row["format_valid"] and not row["reward"] for row in group)

    mixed = [
        group for group in groups.values() if 0 < sum(row["reward"] for row in group) < len(group)
    ]
    repaired = sum(correct_with_redundant_close(row) for row in rows)
    correct = int(sum(row["reward"] for row in rows))
    return dict(
        puzzles=len(groups),
        completions=len(rows),
        strict_correct=correct,
        format_valid=sum(row["format_valid"] for row in rows),
        repeated_thinking_closes=sum(duplicate_close(row) for row in rows),
        missing_thinking_closes=sum("</think>" not in row["text"] for row in rows),
        cap_hits=sum(row["token_limit_hit"] for row in rows),
        correct_with_redundant_close=repaired,
        diagnostic_correct_including_redundant_close=correct + repaired,
        mixed_reward_groups=len(mixed),
        mixed_groups_with_valid_wrong_answer=sum(valid_wrong(group) for group in mixed),
        strict_correct_per_puzzle={
            key: int(sum(row["reward"] for row in group)) for key, group in groups.items()
        },
    )
