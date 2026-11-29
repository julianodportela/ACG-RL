"""Versioned solver contract shared by the new pilot's rewards and evaluation."""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from acg_rl.tasks import TaskConfig
from acg_rl.viability import code_placeholders, count_word, matrix_prompt, placeholder_names

_IMPLEMENTATION = hashlib.sha256(
    b"".join(
        (Path(__file__).parent / name).read_bytes()
        for name in ("protocol.py", "viability.py", "tasks.py")
    )
).hexdigest()


@dataclass(frozen=True)
class SolverProtocol:
    version: str = "solver-pilot-v2"
    enable_thinking: bool = True
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_completion_length: int = 8192
    evaluation_samples: int = 2
    evaluation_seed: int = 144

    def __post_init__(self):
        if self.version != "solver-pilot-v2" or self.enable_thinking is not True:
            raise ValueError("This pilot requires its versioned native-thinking protocol")
        if self.temperature <= 0 or not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError("Invalid sampling recipe")
        if self.max_completion_length < 1 or self.evaluation_samples < 1:
            raise ValueError("Positive completion cap and sample count required")

    @property
    def sha256(self):
        payload = dict(configuration=asdict(self), implementation_sha256=_IMPLEMENTATION)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def prompt(self, task, condition="clues"):
        prompt = matrix_prompt(task, condition, "worked-feedback-v1")
        names = code_placeholders(task.config.length)
        return prompt + (
            "\nResponse contract: Finish your thinking inside one <think>...</think> section. "
            "After </think>, submit exactly one final "
            f"<answer>{' '.join(names)}</answer>, replacing "
            f"{placeholder_names(task.config.length)} "
            f"with the {count_word(task.config.length)} legal integers. "
            "Use answer tags only for the submitted final code. "
            "A code written only in thinking or in a box is not a submitted answer. "
            "Do not repeat the answer tag. Keep the final response to the tagged code."
        )

    def render(self, task, tokenizer, condition="clues"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": self.prompt(task, condition)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

    def score(self, text, target, config):
        # Native Qwen3 emits both boundaries in the generated response. Multiple,
        # orphan or reversed boundaries must not create a selectable answer region.
        opened, closed = text.count("<think>"), text.count("</think>")
        envelope = opened == closed == 1 and text.find("<think>") < text.find("</think>")
        if envelope:
            before, rest = text.split("<think>", 1)
            reasoning, final = rest.split("</think>", 1)
            envelope = not before.strip() and bool(reasoning.strip())
        else:
            final = ""
        if not envelope:
            final = ""
        tag_count = final.count("<answer>")
        matches = re.findall(r"<answer>(.*?)</answer>", final, flags=re.DOTALL)
        single_tag = tag_count == final.count("</answer>") == len(matches) == 1
        body = matches[0].strip() if single_tag else ""
        numeric = bool(re.fullmatch(r"[0-9]+(?:\s+[0-9]+)*", body))
        try:
            code = tuple(map(int, body.split())) if numeric else None
        except ValueError:
            code = None
        length_valid = code is not None and len(code) == config.length
        range_valid = length_valid and all(0 <= x < config.symbols for x in code)
        repetition_valid = range_valid and (config.repeats or len(set(code)) == len(code))
        parsed = code if envelope and single_tag and repetition_valid else None
        valid = parsed is not None
        correct = parsed == tuple(target) if valid else None
        return dict(
            protocol_version=self.version,
            protocol_sha256=self.sha256,
            thinking_closed=closed == 1,
            thinking_structure_valid=envelope,
            final_answer_tags=tag_count,
            final_tag_valid=single_tag,
            numeric_syntax_valid=numeric,
            length_valid=length_valid,
            range_valid=range_valid,
            repetition_valid=repetition_valid,
            parsed_final_code=list(parsed) if valid else None,
            format_valid=valid,
            answer_correct=correct,
            reward=float(valid and correct),
        )


def protocol_reward(protocol):
    def final_answer_reward(completions, answer, task_config, **kwargs):
        result = []
        for completion, target, config in zip(completions, answer, task_config, strict=True):
            text = completion[0]["content"] if isinstance(completion, list) else completion
            result.append(protocol.score(text, target, TaskConfig(**json.loads(config)))["reward"])
        return result

    return final_answer_reward


def validate_advantages(rows):
    """Validate actual GRPO advantages without the legacy whole-completion parser."""
    if not rows or len(rows) % 4:
        raise ValueError("Expected complete four-response groups")
    for start in range(0, len(rows), 4):
        group = rows[start : start + 4]
        if len({r["task_id"] for r in group}) != 1:
            raise ValueError("Mixed task IDs in reward group")
        scores = [r["reward"] for r in group]
        mean = sum(scores) / 4
        std = math.sqrt(sum((s - mean) ** 2 for s in scores) / 3)
        for row in group:
            expected = (row["reward"] - mean) / (std + 1e-4)
            if not math.isfinite(row["advantage"]) or abs(row["advantage"] - expected) > 1e-5:
                raise ValueError("Actual GRPO advantage disagrees with v2 reward")
