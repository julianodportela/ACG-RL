"""Small, uniquely solvable Mastermind tasks and an exact verifier."""

import hashlib
import itertools
import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache


@dataclass(frozen=True)
class TaskConfig:
    length: int = 3
    symbols: int = 4
    max_clues: int = 8
    overlap: float = 0.0
    repeats: bool = True

    def __post_init__(self):
        if self.length < 2 or self.symbols < 2 or self.max_clues < 1:
            raise ValueError("length/symbols must be >= 2 and max_clues >= 1")
        if not self.repeats and self.length > self.symbols:
            raise ValueError("Without repeats, length cannot exceed symbols")
        if not 0 <= self.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        size = self.symbols**self.length if self.repeats else math.perm(self.symbols, self.length)
        if size > 20_000:
            raise ValueError(
                "Exact enumeration is capped at 20,000 codes; use a larger solver later"
            )

    @property
    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Clue:
    guess: tuple[int, ...]
    exact: int
    misplaced: int


def feedback(secret: tuple[int, ...], guess: tuple[int, ...]) -> tuple[int, int]:
    """Count exact matches and remaining multiset matches, including repeated symbols."""
    if len(secret) != len(guess):
        raise ValueError("Codes must have equal length")
    exact = sum(a == b for a, b in zip(secret, guess, strict=True))
    common = sum((Counter(secret) & Counter(guess)).values())
    return exact, common - exact


@lru_cache(maxsize=64)
def code_space(length: int, symbols: int, repeats: bool) -> tuple[tuple[int, ...], ...]:
    if repeats:
        return tuple(itertools.product(range(symbols), repeat=length))
    return tuple(itertools.permutations(range(symbols), length))


@dataclass(frozen=True)
class Task:
    config: TaskConfig
    clues: tuple[Clue, ...]
    answer: tuple[int, ...]

    @property
    def id(self) -> str:
        # Configuration knobs and clue order do not distinguish equivalent puzzles.
        canonical = {
            "length": self.config.length,
            "symbols": self.config.symbols,
            "repeats": self.config.repeats,
            "clues": sorted((c.guess, c.exact, c.misplaced) for c in self.clues),
        }
        return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()

    def prompt(self, version: str = "original") -> str:
        if version not in {"original", "length-matched-v1"}:
            raise ValueError(f"Unknown prompt version: {version}")
        example = "0 1 2"
        if version == "length-matched-v1":
            example = " ".join(str(i % self.config.symbols) for i in range(self.config.length))
        rows = "\n".join(
            f"{' '.join(map(str, c.guess))} -> exact={c.exact}, misplaced={c.misplaced}"
            for c in self.clues
        )
        return (
            f"Find the unique secret code of length {self.config.length}. "
            f"Symbols are integers 0 through {self.config.symbols - 1}. "
            f"Repeated symbols are {'allowed' if self.config.repeats else 'not allowed'}.\n"
            "Each clue gives the number of symbols in the correct position (exact), and "
            "the number of additional matching symbols in wrong positions (misplaced). "
            "Each occurrence counts at most once.\n"
            f"{rows}\nReturn the code as <answer>{example}</answer>, adjusted to the code length."
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "config": asdict(self.config),
            "clues": [asdict(c) for c in self.clues],
            "answer": self.answer,
            "prompt": self.prompt(),
        }

    @classmethod
    def from_dict(cls, row: dict) -> "Task":
        task = cls(
            TaskConfig(**row["config"]),
            tuple(Clue(tuple(c["guess"]), c["exact"], c["misplaced"]) for c in row["clues"]),
            tuple(row["answer"]),
        )
        if row.get("id", task.id) != task.id or row.get("prompt", task.prompt()) != task.prompt():
            raise ValueError("Task ID or prompt does not match its contents")
        if solutions(task) != [task.answer]:
            raise ValueError("Task must have exactly one solution matching its stored answer")
        return task


def solutions(task: Task) -> list[tuple[int, ...]]:
    return [
        code
        for code in code_space(task.config.length, task.config.symbols, task.config.repeats)
        if all(feedback(code, c.guess) == (c.exact, c.misplaced) for c in task.clues)
    ]


def generate(config: TaskConfig, seed: int) -> Task:
    """Rejection-sample informative clues until exactly one solution remains.

    max_clues is a budget, not a promised clue count. overlap is the probability
    of copying each position from the previous guess before legality filtering.
    """
    rng = random.Random(seed)
    universe = code_space(config.length, config.symbols, config.repeats)
    for _ in range(50):
        answer = rng.choice(universe)
        candidates = list(universe)
        clues: list[Clue] = []
        previous = None
        for _ in range(config.max_clues):
            for _ in range(300):
                guess = rng.choice(universe)
                if previous is not None:
                    guess = tuple(
                        a if rng.random() < config.overlap else b
                        for a, b in zip(previous, guess, strict=True)
                    )
                if not config.repeats and len(set(guess)) != config.length:
                    continue
                # Avoid directly revealing the answer in a clue.
                if guess == answer or any(c.guess == guess for c in clues):
                    continue
                result = feedback(answer, guess)
                narrowed = [code for code in candidates if feedback(code, guess) == result]
                if len(narrowed) < len(candidates):
                    break
            else:
                break
            clues.append(Clue(guess, *result))
            candidates = narrowed
            previous = guess
            if len(candidates) == 1:
                return Task(config, tuple(clues), answer)
    raise RuntimeError(f"Could not generate a unique puzzle within clue budget: {config.key}")


def parse_answer(text: str, config: TaskConfig) -> tuple[int, ...] | None:
    tags = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    if len(tags) != 1 or text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return None
    body = tags[0].strip()
    if not re.fullmatch(r"[0-9]+(?:\s+[0-9]+)*", body):
        return None
    code = tuple(map(int, body.split()))
    if len(code) != config.length or any(x >= config.symbols for x in code):
        return None
    if not config.repeats and len(set(code)) != len(code):
        return None
    return code


def reward(task: Task, completion: str) -> float:
    return float(parse_answer(completion, task.config) == task.answer)
