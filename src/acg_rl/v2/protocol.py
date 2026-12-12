"""Config-general native-thinking prompt and target-blind final-answer scorer.

For the focused v3 cell (length 2, three symbols, repeats) the user prompt is byte-identical
to the v3 native prompt, so v2 numbers there are comparable with the frozen v3 results.
The scorer follows the v3 rule: take the text after the last thinking close, refuse a
segment that reopens thinking, and parse the last complete answer tag before consulting
the target. Capped responses are scored by the same rule and flagged separately.
"""

import re

from acg_rl.tasks import Task, TaskConfig, parse_answer

VERSION = "acg-v2-native-1"
_PLACEHOLDERS = "xyzwvutsrqponmlkjihgfedcba"
_COUNT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
EXAMPLES = (
    "Feedback examples only; letters illustrate the rules and are not puzzle answers.\n"
    "If the secret were A B and the guess B A, feedback would be exact=0, misplaced=2.\n"
    "If the secret were A A and the guess A B, feedback would be exact=1, misplaced=0: "
    "B is absent, and the guess contains only one A.\n"
    "If the secret were C C and the guess A B, feedback would be exact=0, misplaced=0."
)
NATIVE_SUFFIX = "\nPut only the tagged code in your final response."
_ANSWER = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)


def placeholders(length: int) -> list[str]:
    if not 1 <= length <= len(_PLACEHOLDERS):
        raise ValueError("Unsupported code length")
    return list(_PLACEHOLDERS[:length])


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def format_instruction(config: TaskConfig) -> str:
    names = placeholders(config.length)
    count = _COUNT_WORDS.get(config.length, str(config.length))
    return (
        f"Return the code as exactly {count} integers separated by a space inside one "
        f"answer tag: <answer>{' '.join(names)}</answer>. Replace {_join(names)} with "
        "legal symbols."
    )


def rules_text(config: TaskConfig) -> str:
    return (
        "The secret must satisfy every clue. Exact counts matching symbols in the same "
        "position. Total matches counts matching symbol occurrences regardless of position: "
        "for each symbol, use the smaller of its count in the guess and its count in the "
        "secret, then add across symbols. Misplaced equals total matches minus exact. Count "
        "each occurrence once. A symbol absent from the guess cannot contribute a match to "
        "that clue. Exact=0 and misplaced=0 means every symbol in that guess is absent from "
        f"the secret. Repeated symbols are {'allowed' if config.repeats else 'not allowed'} "
        "in this puzzle."
    )


def user_prompt(task: Task) -> str:
    """Never consults task.answer."""
    lines = task.prompt().splitlines()
    parts = [
        lines[0],
        rules_text(task.config),
        EXAMPLES,
        "Now solve the actual numeric puzzle below using its clues.",
        *lines[2:-1],
        format_instruction(task.config),
    ]
    return "\n".join(parts) + NATIVE_SUFFIX


def render(task: Task, tokenizer) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt(task)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def assistant_prefix(prompt: str) -> str:
    """Assistant-turn text the chat template already wrote into the prompt.

    Qwen3 templates end the prompt at the assistant header (prefix ""); Qwen3.5 templates also
    open the thinking block ("<think>\n"). Scoring prepends this prefix so the v3 rule (refuse
    a final segment inside an unclosed thinking block) sees the whole assistant turn.
    """
    marker = "<|im_start|>assistant\n"
    at = prompt.rfind(marker)
    return prompt[at + len(marker) :] if at >= 0 else ""


def extract(text: str, config: TaskConfig):
    boundary = text.rfind("</think>")
    final = text[boundary + len("</think>") :] if boundary >= 0 else text
    if "<think>" in final:
        return None
    matches = list(_ANSWER.finditer(final))
    if not matches:
        return None
    try:
        return parse_answer(matches[-1].group(0), config)
    except ValueError:  # e.g. integers beyond Python's digit limit
        return None


def score(text: str, task: Task, finished: bool) -> dict:
    code = extract(text, task.config)
    correct = code is not None and code == task.answer
    return dict(
        reward=1.0 if correct else 0.0,
        correct=correct,
        parseable=code is not None,
        capped=not finished,
        think_closed="</think>" in text,
        final_code=list(code) if code is not None else None,
    )


def outcome(result: dict) -> str:
    """correct / wrong (parseable but wrong) / capped (no answer, hit cap) / invalid."""
    if result["correct"]:
        return "correct"
    if result["parseable"]:
        return "wrong"
    return "capped" if result["capped"] else "invalid"
