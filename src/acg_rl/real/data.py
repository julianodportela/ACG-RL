"""Prompt pools: records with attributes, prompt rendering, stable seeds."""

import hashlib
import json
import re
from pathlib import Path

SUFFIX = {
    "math": "Let's think step by step and output the final answer within \\boxed{}.",
    "numeric": "Let's think step by step and output the final answer within \\boxed{}.",
    "mcq": "Let's think step by step and output the letter of the correct option within \\boxed{}.",
}
PROMPT_VERSION = "acg-real-prompt-1"


def load(path):
    with open(path, encoding="utf-8", newline="\n") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids")
    return rows


def user_prompt(rec) -> str:
    return f"{rec['q']}\n\n{SUFFIX[rec['kind']]}"


def render(rec, tokenizer, thinking: bool) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt(rec)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(thinking),
    )


def assistant_prefix(prompt: str) -> str:
    marker = "<|im_start|>assistant\n"
    at = prompt.rfind(marker)
    return prompt[at + len(marker) :] if at >= 0 else ""


def problem_key(text: str) -> str:
    """Duplicate-detection key: the problem text with everything but lowercase letters and digits removed."""
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", "", text.lower()).encode()).hexdigest()


def seed_of(*parts) -> int:
    text = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % (2**31 - 1)


def pool_name(path) -> str:
    path = Path(path)
    return f"{path.parent.name}.{path.stem}"
