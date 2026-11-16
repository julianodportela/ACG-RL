"""Exact-answer evaluation with auditable per-puzzle results."""

import json
import math
import random
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from acg_rl.data import digest, read_tasks
from acg_rl.tasks import Task, parse_answer, reward, solutions


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class Solver(Protocol):
    def __call__(self, task: Task) -> Completion: ...


def oracle(task: Task) -> Completion:
    candidates = solutions(task)
    if len(candidates) != 1:
        raise ValueError("Oracle requires a uniquely solvable puzzle")
    return Completion(f"<answer>{' '.join(map(str, candidates[0]))}</answer>")


def invalid_solver(task: Task) -> Completion:
    """Deliberately invalid control for checking reward plumbing."""
    return Completion("No answer")


class HFSolver:
    def __init__(
        self,
        model: str,
        revision: str | None,
        max_new_tokens: int,
        seed: int,
        prompt_version: str = "original",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        # cuDNN SDPA failed in concurrent H200 decoding with this pinned stack.
        # Keep the backend identical for base and adapter evaluations.
        torch.backends.cuda.enable_cudnn_sdp(False)
        self.cudnn_sdp_enabled = torch.backends.cuda.cudnn_sdp_enabled()
        set_seed(seed)
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        if prompt_version not in {"original", "length-matched-v1"}:
            raise ValueError(f"Unknown prompt version: {prompt_version}")
        self.prompt_version = prompt_version
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, torch_dtype="auto", device_map="auto"
        )
        self.model.eval()
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None)

    def __call__(self, task: Task) -> Completion:
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": task.prompt(self.prompt_version)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        start = inputs["input_ids"].shape[1]
        completion = generated[0, start:]
        return Completion(
            self.tokenizer.decode(completion, skip_special_tokens=True), start, len(completion)
        )


def wilson(correct: int, total: int) -> list[float]:
    z = 1.96
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def evaluate(path: Path, solver: Solver, metadata: dict | None = None) -> dict:
    split, tasks = read_tasks(path)
    rows = []
    grouped = defaultdict(list)
    for task in tasks:
        completion = solver(task)
        score = reward(task, completion.text)
        rows.append(
            {
                "id": task.id,
                "config_key": task.config.key,
                "score": score,
                "format_valid": parse_answer(completion.text, task.config) is not None,
                **asdict(completion),
            }
        )
        grouped[task.config.key].append(score)
    correct = int(sum(row["score"] for row in rows))
    try:
        repo = Path(__file__).resolve().parents[2]
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, dirty = None, True
    return {
        "schema_version": 1,
        "split": split,
        "dataset_sha256": digest(path),
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": revision,
        "git_dirty": dirty,
        "metadata": metadata or {},
        "count": len(tasks),
        "accuracy": correct / len(tasks),
        "accuracy_ci95": wilson(correct, len(tasks)),
        "format_valid_rate": sum(row["format_valid"] for row in rows) / len(tasks),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "by_config": {
            key: {"count": len(scores), "accuracy": sum(scores) / len(scores)}
            for key, scores in sorted(grouped.items())
        },
        "results": rows,
    }


def learning_value(
    before: dict, after: dict, training_tokens: int, *, allowed_splits=("hard_dev",)
) -> dict:
    """Paired accuracy change on a frozen split; training rewards cannot be supplied here.

    This measures association with the intervening solver update, not a causal
    counterfactual advantage over another curriculum.
    """
    if before["split"] not in allowed_splits or after["split"] not in allowed_splits:
        raise ValueError(
            f"Selector reward must come from {sorted(allowed_splits)}, never train or final tests"
        )
    if before["split"] != after["split"]:
        raise ValueError("Paired evaluations must use the same split")
    if before["dataset_sha256"] != after["dataset_sha256"]:
        raise ValueError("Paired evaluations must use exactly the same frozen dataset")
    # Checkpoints necessarily change across training; the decoding protocol must not.
    for key in (
        "backend",
        "max_new_tokens",
        "seed",
        "enable_thinking",
        "do_sample",
        "cudnn_sdp_enabled",
    ):
        if before.get("metadata", {}).get(key) != after.get("metadata", {}).get(key):
            raise ValueError(f"Evaluation settings changed between measurements: {key}")
    if before.get("metadata", {}).get("prompt_version", "original") != after.get(
        "metadata", {}
    ).get("prompt_version", "original"):
        raise ValueError("Evaluation settings changed between measurements: prompt_version")
    if training_tokens <= 0:
        raise ValueError("training_tokens must be positive")
    left = {r["id"]: r["score"] for r in before["results"]}
    right = {r["id"]: r["score"] for r in after["results"]}
    if not left or left.keys() != right.keys():
        raise ValueError("Paired evaluations must contain identical nonempty puzzle IDs")
    if len(left) != len(before["results"]) or len(right) != len(after["results"]):
        raise ValueError("Duplicate puzzle IDs in evaluation")
    if any(
        not isinstance(score, (int, float)) or not 0 <= score <= 1
        for score in [*left.values(), *right.values()]
    ):
        raise ValueError("Expected per-puzzle scores within [0, 1]")
    deltas = [right[key] - left[key] for key in sorted(left)]
    gain = sum(deltas) / len(deltas)
    return {
        "gain": gain,
        "gain_ci95_bootstrap": paired_bootstrap(deltas),
        "gain_per_1k_training_tokens": gain * 1000 / training_tokens,
        "training_tokens": training_tokens,
        "pairs": len(deltas),
        "dataset_sha256": before["dataset_sha256"],
    }


def paired_bootstrap(deltas, *, resamples=1000, seed=0):
    """Paired bootstrap CI over matched items: a noise diagnostic, not a
    multiple-testing guarantee."""
    if resamples < 1:
        raise ValueError("paired_bootstrap needs at least one resample")
    rng = random.Random(seed)
    boot = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(resamples))
    return [boot[int(0.025 * resamples)], boot[int(0.975 * resamples) - 1]]


def paired_delta(left_scores: dict, right_scores: dict) -> dict:
    """Mean right-minus-left difference over identical ID sets, with a paired
    bootstrap interval. Inputs map puzzle ID to a fractional score."""
    if not left_scores or left_scores.keys() != right_scores.keys():
        raise ValueError("Paired deltas need identical nonempty ID sets")
    deltas = [right_scores[key] - left_scores[key] for key in sorted(left_scores)]
    return {
        "delta": sum(deltas) / len(deltas),
        "delta_ci95_bootstrap": paired_bootstrap(deltas),
        "pairs": len(deltas),
    }


def save_report(report: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {path}")
    path.write_text(json.dumps(report, indent=2) + "\n")
