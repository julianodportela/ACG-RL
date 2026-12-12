"""Bounded multi-configuration screen: measure where GRPO reward signal lives.

The screen samples the base solver on a grid of task configurations without
optimizer updates. Its summary separates the reward groups that carry a usable
correctness gradient (correct versus valid wrong answers) from groups whose
variance only reflects truncation or invalid output, which last run's mixed-group
count conflated.
"""

import hashlib
import itertools
from collections import Counter, defaultdict

from acg_rl.focused_calibration import clue_features
from acg_rl.pilot import metrics
from acg_rl.tasks import TaskConfig, generate

SCREEN_SEED = 70142
PUZZLES_PER_CELL = 8
RESPONSES_PER_PUZZLE = 4


def screen_cells(max_clues=6, overlap=0.0):
    """The proposed eight-cell task space for the multi-configuration screen."""
    return [
        TaskConfig(
            length=length,
            symbols=symbols,
            repeats=repeats,
            max_clues=max_clues,
            overlap=overlap,
        )
        for length, symbols, repeats in itertools.product((2, 3), (3, 4), (True, False))
    ]


def cell_slug(config):
    """Short readable label, e.g. l2-s3-rep."""
    return f"l{config.length}-s{config.symbols}-{'rep' if config.repeats else 'norep'}"


def prepare_cells(configs, per_cell=PUZZLES_PER_CELL, seed=SCREEN_SEED):
    """Deterministically generate unique-solution puzzles for every cell."""
    if type(per_cell) is not int or per_cell < 1:
        raise ValueError("per_cell must be a positive puzzle count")
    cells = {}
    for config in configs:
        base = int(hashlib.sha256(f"{seed}:{config.key}".encode()).hexdigest()[:8], 16)
        tasks, seen, attempts = [], set(), 0
        while len(tasks) < per_cell and attempts < 1000:
            attempts += 1
            task = generate(config, base + attempts)
            if task.id not in seen:
                seen.add(task.id)
                tasks.append(task)
        if len(tasks) < per_cell:
            raise RuntimeError(f"Could not generate {per_cell} distinct puzzles for {config.key}")
        cells[config.key] = tasks
    return cells


def outcome(row):
    """One sampled response: correct, valid wrong answer, capped, or invalid."""
    if row["reward"]:
        return "correct"
    if row.get("answer_parseable", row["format_valid"]):
        return "valid_wrong"
    if row["token_limit_hit"]:
        return "capped"
    return "invalid"


GROUP_KINDS = (
    "all_correct",
    "correct_vs_valid_wrong",
    "correct_vs_capped_or_invalid",
    "valid_wrong_only",
    "capped_or_invalid_only",
)


def group_kind(group):
    """Classify one reward group by where its gradient actually comes from.

    Only groups mixing correct answers with valid wrong answers carry a
    correctness gradient; correct-versus-capped variance mostly trains answer
    termination, which polluted last run's mixed-group count.
    """
    kinds = Counter(outcome(r) for r in group)
    if kinds["correct"] == len(group):
        return "all_correct"
    if kinds["correct"] and kinds["valid_wrong"]:
        return "correct_vs_valid_wrong"
    if kinds["correct"]:
        return "correct_vs_capped_or_invalid"
    if kinds["valid_wrong"]:
        return "valid_wrong_only"
    return "capped_or_invalid_only"


def summarize_cell(rows, tasks):
    """Metrics for one evaluated cell, including the group taxonomy."""
    if not rows:
        return dict(completions=0)
    summary = metrics(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["task_id"]].append(row)
    kinds = Counter(group_kind(group) for group in groups.values())
    summary.update(
        group_kinds={kind: kinds[kind] for kind in GROUP_KINDS},
        informative_group_rate=kinds["correct_vs_valid_wrong"] / len(groups),
        realized_clue_counts=dict(sorted(Counter(len(t.clues) for t in tasks).items())),
        clue_patterns=dict(sorted(Counter(clue_features(t)["pattern"] for t in tasks).items())),
        structure_count=len({clue_features(t)["structure_id"] for t in tasks}),
    )
    return summary


def summarize_screen(evaluations):
    """Aggregate per-(cap, cell) evaluation reports into the screen summary.

    evaluations: {(cap, config_key): {"tasks": [...], "rows": [...]}}
    """
    cells = {}
    for (cap, config_key), evaluation in sorted(evaluations.items()):
        cells.setdefault(str(cap), {})[config_key] = summarize_cell(
            evaluation["rows"], evaluation["tasks"]
        )
    return dict(
        caps=sorted({cap for cap, _ in evaluations}),
        cells=cells,
        completions=sum(
            cell["completions"] for per_cap in cells.values() for cell in per_cap.values()
        ),
        sampled_completion_tokens=sum(
            cell.get("completion_tokens", 0)
            for per_cap in cells.values()
            for cell in per_cap.values()
        ),
    )
