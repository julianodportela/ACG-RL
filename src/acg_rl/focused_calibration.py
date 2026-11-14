"""Freeze replay/fresh puzzles and summarize repeated samples in one task region."""

import hashlib
import itertools
import json
import math
from collections import defaultdict

from acg_rl.calibration import CONDITIONS, condition_metrics
from acg_rl.curriculum import FreshTaskStream
from acg_rl.tasks import TaskConfig, code_space

FOCUS = TaskConfig(length=2, symbols=3, repeats=True, max_clues=6, overlap=0.0)
FOCUS_MANIFEST_SHA256 = "613fb87a2d77c508219111958dce87aba1daf351ddc19cbfc7f817bd48c26571"


_MAX_STRUCTURAL_VARIANTS = 1_000_000


def structure_id(task):
    """Identify equal clue structures under symbol and position renaming, not new samples.

    Only symbols used in the clues need renaming: compressing the codomain to the
    used symbols' rank preserves the canonical minimum while keeping the search
    factorial in the used-symbol count, not the alphabet size. The identifier is
    comparable only within one task configuration."""
    used = sorted({symbol for clue in task.clues for symbol in clue.guess})
    variants = math.factorial(len(used)) * math.factorial(task.config.length)
    if variants > _MAX_STRUCTURAL_VARIANTS:
        raise ValueError(
            "Exact structural canonicalization exceeds the variant bound; "
            "this configuration needs a different structural analysis"
        )
    canonical = min(
        sorted(
            (tuple(rename[clue.guess[i]] for i in positions), clue.exact, clue.misplaced)
            for clue in task.clues
        )
        for rename in (
            dict(zip(used, values, strict=True))
            for values in itertools.permutations(range(len(used)))
        )
        for positions in itertools.permutations(range(task.config.length))
    )
    return hashlib.sha256(json.dumps(canonical).encode()).hexdigest()


def clue_features(task):
    """Classify from the supplied clues before observing any model responses."""
    excluded = {symbol for c in task.clues if c.exact == c.misplaced == 0 for symbol in c.guess}
    candidates = [
        code
        for code in code_space(task.config.length, task.config.symbols, task.config.repeats)
        if not set(code) & excluded
    ]
    return dict(
        pattern="zero_feedback_suffices" if len(candidates) == 1 else "other_feedback_needed",
        realized_clues=len(task.clues),
        zero_feedback_clues=sum(c.exact == c.misplaced == 0 for c in task.clues),
        structure_id=structure_id(task),
    )


def prepare_cohorts(benchmarks, fresh_count=16, generation_seed=2042):
    if type(fresh_count) is not int or fresh_count < 4 or fresh_count % 4:
        raise ValueError("fresh_count must be a positive multiple of four")
    if benchmarks.manifest_sha256 != FOCUS_MANIFEST_SHA256:
        raise ValueError("Focused replay requires the unchanged calibration-v1 manifest")
    replay = sorted((t for t in benchmarks.training_tasks if t.config == FOCUS), key=lambda t: t.id)
    if len(replay) != 8:
        raise ValueError("Expected the eight frozen training puzzles in the selected region")
    fresh = FreshTaskStream(benchmarks, generation_seed).batch(FOCUS, fresh_count)
    if {t.id for t in fresh} & benchmarks.excluded_ids:
        raise ValueError("Fresh calibration puzzles cannot reuse benchmark IDs")
    return {"replay": replay, "fresh": fresh}


def describe_cohorts(cohorts):
    metadata = {
        t.id: {"cohort": name, **clue_features(t)} for name, tasks in cohorts.items() for t in tasks
    }
    replay_structures = {metadata[t.id]["structure_id"] for t in cohorts["replay"]}
    fresh_ids = [t.id for t in cohorts["fresh"]]
    return dict(
        tasks=metadata,
        unique_structures={
            name: len({metadata[t.id]["structure_id"] for t in tasks})
            for name, tasks in cohorts.items()
        },
        fresh_puzzles_structurally_equivalent_to_replay=sum(
            metadata[task_id]["structure_id"] in replay_structures for task_id in fresh_ids
        ),
        note="Fresh means new canonical puzzle IDs; relabeled structures can recur. "
        "Repeated samples and equivalent structures are not independent new puzzles.",
    )


def summarize_focus(rows, cohorts, rounds):
    features = describe_cohorts(cohorts)
    known = features["tasks"]
    grouped = defaultdict(list)
    for row in rows:
        if row["task_id"] not in known or row["cohort"] != known[row["task_id"]]["cohort"]:
            raise ValueError("Unknown or mislabeled focused puzzle")
        if row["condition"] not in CONDITIONS or not 0 <= row["round"] < rounds:
            raise ValueError("Invalid condition or repetition")
        grouped[(row["task_id"], row["condition"], row["round"])].append(row)
    if any(len(group) != 4 for group in grouped.values()):
        raise ValueError("Focused analysis requires complete four-sample groups")

    def metrics(selected):
        return {
            condition: condition_metrics([r for r in selected if r["condition"] == condition])
            for condition in CONDITIONS
            if any(r["condition"] == condition for r in selected)
        }

    cohort_metrics, patterns, per_puzzle = {}, {}, []
    for name, tasks in cohorts.items():
        cohort_metrics[name] = metrics([r for r in rows if r["cohort"] == name])
        patterns[name] = {}
        for label in ("zero_feedback_suffices", "other_feedback_needed"):
            ids = {t.id for t in tasks if known[t.id]["pattern"] == label}
            patterns[name][label] = dict(
                planned_puzzles=len(ids),
                conditions=metrics([r for r in rows if r["task_id"] in ids]),
            )
        for task in tasks:
            per_puzzle.append(
                dict(
                    task_id=task.id,
                    **known[task.id],
                    expected_samples_per_condition=rounds * 4,
                    conditions=metrics([r for r in rows if r["task_id"] == task.id]),
                )
            )
    expected = sum(len(tasks) for tasks in cohorts.values()) * rounds * 4 * len(CONDITIONS)
    return dict(
        complete=len(rows) == expected,
        completions=len(rows),
        expected_completions=expected,
        cohorts=cohort_metrics,
        patterns=patterns,
        per_puzzle=per_puzzle,
        structures={k: v for k, v in features.items() if k != "tasks"},
        uniform_legal_guess_accuracy=1 / 9,
        target_accuracy=0.5,
        optimizer_updates=0,
        ready_for_training=None,
    )
