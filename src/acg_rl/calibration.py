"""CPU-only planning and analysis for a bounded, train-only sampled reward screen."""

import hashlib
import json
import math
import random
from collections import defaultdict

from acg_rl.evaluation import wilson
from acg_rl.tasks import parse_answer, reward

CONDITIONS = ("clues", "no_clues")


def make_probe_sampler(
    trainer,
    tokenizer,
    out,
    prompt_version="original",
    *,
    prompt_builder=None,
    enable_thinking=False,
):
    """Use the existing audited GRPO generation path and return its journal records."""

    def sampler(batch, condition):
        inputs = []
        for task in batch:
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            prompt_builder(task, condition)
                            if prompt_builder
                            else probe_prompt(task, condition, prompt_version)
                        ),
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            row = dict(
                prompt=prompt,
                answer=list(task.answer),
                task_config=task.config.key,
                task_id=task.id,
            )
            inputs.extend([row] * 4)
        journal = out / "rollouts.jsonl"
        offset = journal.stat().st_size if journal.exists() else 0
        trainer._generate_and_score_completions(inputs)
        with journal.open() as stream:
            stream.seek(offset)
            return [json.loads(line) for line in stream]

    return sampler


def partition_tasks(tasks, prompts_per_stage=4, seed=1042):
    """Reserve confirmation puzzles before any scores; never pad with duplicates."""
    if type(prompts_per_stage) is not int or prompts_per_stage < 4 or prompts_per_stage % 4:
        raise ValueError("prompts_per_stage must be a positive multiple of four")
    if not tasks or len({t.id for t in tasks}) != len(tasks):
        raise ValueError("Supply nonempty, unique training puzzles")
    grouped = defaultdict(list)
    for task in tasks:
        grouped[task.config.key].append(task)
    result = {}
    for key, group in sorted(grouped.items()):
        if len(group) < 2 * prompts_per_stage:
            raise ValueError(f"Need {2 * prompts_per_stage} distinct training puzzles for {key}")
        group = sorted(group, key=lambda t: t.id)
        rng = random.Random(int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16))
        rng.shuffle(group)
        result[key] = {
            "screen": group[:prompts_per_stage],
            "confirm": group[prompts_per_stage : 2 * prompts_per_stage],
        }
    return result


def probe_prompt(task, condition, version="original"):
    """Controls never consult the answer, and never claim withheld clues imply uniqueness."""
    original = task.prompt(version)
    if condition == "clues":
        return original
    if condition != "no_clues":
        raise ValueError("Unknown calibration condition")
    prefix = original.split("\n", 1)[0].replace(
        "Find the unique secret code", "Guess a secret code"
    )
    ending = original.rsplit("\n", 1)[1]
    return (
        prefix
        + "\nNo clues are provided. Choose one legal code; the secret is not determined.\n"
        + ending
    )


def validate_probe_rows(rows, tasks, completion_cap):
    """Recompute scores and group advantages from saved raw completions."""
    if len(rows) != 4 * len(tasks):
        raise ValueError("Expected four completions for each probe puzzle")
    if len({row["group_id"] for row in rows}) != len(tasks):
        raise ValueError("Each puzzle must have its own prompt group")
    for index, task in enumerate(tasks):
        group = rows[index * 4 : index * 4 + 4]
        if len({r["group_id"] for r in group}) != 1:
            raise ValueError("A prompt's four completions must share a group ID")
        if [r["sample_index"] for r in group] != list(range(4)):
            raise ValueError("Expected four distinct, ordered sample indexes")
        scores = []
        for row in group:
            if row["task_id"] != task.id or row["config_key"] != task.config.key:
                raise ValueError("Probe task/configuration mismatch")
            score = reward(task, row["text"])
            if row["reward"] != score:
                raise ValueError("Saved reward disagrees with exact verifier")
            if row["format_valid"] != (parse_answer(row["text"], task.config) is not None):
                raise ValueError("Saved format flag disagrees with parser")
            length = row["output_tokens"]
            if not 0 < length == len(row["completion_ids"]) <= completion_cap:
                raise ValueError("Invalid generated-token accounting")
            if row["token_limit_hit"] != (length == completion_cap):
                raise ValueError("Saved cap flag disagrees with generated length")
            scores.append(score)
        mean = sum(scores) / 4
        std = math.sqrt(sum((s - mean) ** 2 for s in scores) / 3)
        if any(
            not math.isfinite(r["advantage"])
            or abs(r["advantage"] - (s - mean) / (std + 1e-4)) > 1e-5
            for r, s in zip(group, scores, strict=True)
        ):
            raise ValueError("Recorded advantage disagrees with binary reward group")


def condition_metrics(rows):
    if not rows:
        raise ValueError("Cannot summarize an empty probe")
    grouped, puzzles = defaultdict(list), defaultdict(list)
    for row in rows:
        grouped[row["group_id"]].append(row)
        puzzles[row["task_id"]].append(row["reward"])
    if any(
        len(group) != 4 or len({r["task_id"] for r in group}) != 1 for group in grouped.values()
    ):
        raise ValueError("Expected complete four-sample prompt groups")
    mixed = sum(0 < sum(r["reward"] for r in g) < 4 for g in grouped.values())
    tokens = sum(r["output_tokens"] for r in rows)
    correct = int(sum(r["reward"] for r in rows))
    return dict(
        prompts=len(puzzles),
        groups=len(grouped),
        completions=len(rows),
        correct=correct,
        accuracy=correct / len(rows),
        accuracy_ci95_wilson_descriptive=wilson(correct, len(rows)),
        mixed_groups=mixed,
        mixed_group_rate=mixed / len(grouped),
        mixed_groups_per_10k_tokens=mixed * 10000 / tokens,
        format_valid_rate=sum(r["format_valid"] for r in rows) / len(rows),
        token_limit_rate=sum(r["token_limit_hit"] for r in rows) / len(rows),
        sampled_completion_tokens=tokens,
        per_prompt_accuracy={key: sum(v) / len(v) for key, v in sorted(puzzles.items())},
    )


def compare_conditions(rows, config):
    metrics = {c: condition_metrics([r for r in rows if r["condition"] == c]) for c in CONDITIONS}
    left, right = metrics["clues"], metrics["no_clues"]
    if left["per_prompt_accuracy"].keys() != right["per_prompt_accuracy"].keys():
        raise ValueError("Clue/control conditions must use identical puzzle targets")
    if left["completions"] != right["completions"]:
        raise ValueError("Clue/control conditions must have identical sample counts")
    size = (
        config.symbols**config.length
        if config.repeats
        else math.perm(config.symbols, config.length)
    )
    gain = left["accuracy"] - right["accuracy"]
    return dict(
        config_key=config.key,
        conditions=metrics,
        uniform_legal_guess_accuracy=1 / size,
        clue_minus_no_clue_accuracy=gain,
        has_mixed_rewards=left["mixed_groups"] > 0,
    )


def rank_screen(rows, configs):
    comparisons = [
        compare_conditions([r for r in rows if r["config_key"] == c.key], c) for c in configs
    ]
    return sorted(
        comparisons,
        key=lambda r: (
            not r["has_mixed_rewards"],
            abs(r["conditions"]["clues"]["accuracy"] - 0.5),
            -r["conditions"]["clues"]["mixed_groups_per_10k_tokens"],
            r["config_key"],
        ),
    )


def restore_calibration_inputs(destination, archive, inventory):
    """Restore all frozen splits without replacing any differing local files."""
    import tarfile

    from acg_rl.data import digest

    inv = json.loads(inventory.read_text())
    if digest(archive) != inv["archive_sha256"]:
        raise ValueError("Calibration archive checksum mismatch")
    names = ("train.jsonl", "hard_dev.jsonl", "test_id.jsonl", "test_ood.jsonl", "manifest.json")
    entries = {entry["path"]: entry["sha256"] for entry in inv["files"]}
    pending = {}
    with tarfile.open(archive) as stream:
        for name in names:
            member = f"data/calibration-v1/{name}"
            raw = stream.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() != entries[member]:
                raise ValueError("Archived calibration member checksum mismatch")
            path = destination / name
            if path.exists() and path.read_bytes() != raw:
                raise ValueError(f"Refusing to replace different local input: {path}")
            pending[path] = raw
    destination.mkdir(parents=True, exist_ok=True)
    for path, raw in pending.items():
        if not path.exists():
            path.write_bytes(raw)
