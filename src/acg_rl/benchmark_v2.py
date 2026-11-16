"""Benchmark v2: five structure-disjoint data roles over a selected cell list.

Unlike calibration-v1 (independent per-split generation), v2 generates one task
pool per cell and partitions it by clue structure, so no structure_id appears in
two roles. The manifest keeps the calibration-v1 schema, so Benchmarks.load,
FixedTrainingPool, FreshTaskStream and the run audit work unchanged; artifact
entries additionally carry coverage descriptions.
"""

import hashlib
import json
from collections import defaultdict

from acg_rl.curriculum import Benchmarks, FeedbackSet
from acg_rl.data import digest, read_tasks
from acg_rl.focused_calibration import structure_id
from acg_rl.pilot import descriptions
from acg_rl.screen import cell_slug, screen_cells
from acg_rl.tasks import Task, generate

SEED = 2042
DEFAULT_COUNTS = {"train": 28, "hard_dev": 8, "feedback": 8, "test_id": 8, "test_ood": 8}
DEFAULT_POOL_PER_CELL = 160
# Rarest roles claim structure groups first; the training pool is last.
ROLE_ORDER = ("test_id", "hard_dev", "feedback", "train")
STRUCTURAL_ROLES = ("train", "hard_dev", "feedback", "test_id", "test_ood")


def _rank(seed, *parts):
    key = ":".join([str(seed), *(str(p) for p in parts)])
    return hashlib.sha256(key.encode()).hexdigest()


def resolve_cells(slugs, ood_slug):
    """Map cell slugs to TaskConfigs; the OOD cell must stay out of training."""
    known = {cell_slug(config): config for config in screen_cells()}
    unknown = sorted(set(slugs) - set(known) | ({ood_slug} - set(known)))
    if unknown:
        raise ValueError(f"Unknown cell slugs: {', '.join(unknown)}")
    if len(set(slugs)) != len(slugs):
        raise ValueError("Duplicate cell slugs")
    if ood_slug in slugs:
        raise ValueError("The OOD cell cannot also be a training cell")
    return [known[s] for s in slugs], known[ood_slug]


def generate_pool(config, count, seed, allow_short=False):
    """Deterministically generate `count` distinct puzzles for one cell.

    The number of distinct solvable puzzles per cell is bounded by the clue-set
    space: l3-s3-norep supports only ~24. With allow_short, an exhausted pool
    returns what it found so callers can check the actual support.
    """
    if type(count) is not int or count < 1:
        raise ValueError("Pool size must be a positive puzzle count")
    base = int(hashlib.sha256(f"{seed}:{config.key}".encode()).hexdigest()[:8], 16)
    tasks, seen, attempts = [], set(), 0
    limit = max(5000, count * 30)
    while len(tasks) < count and attempts < limit:
        attempts += 1
        task = generate(config, base + attempts)
        if task.id not in seen:
            seen.add(task.id)
            tasks.append(task)
    if len(tasks) < count and not allow_short:
        raise RuntimeError(
            f"Could not generate {count} distinct puzzles for {config.key}: "
            f"only {len(tasks)} found in {limit} attempts (cell support exhausted)"
        )
    return tasks


def _partition(pool, counts, seed):
    """Assign whole structure groups to one role each, preferring unseen answers."""
    groups = defaultdict(list)
    for task in pool:
        groups[structure_id(task)].append(task)
    order = sorted(groups, key=lambda s: _rank(seed, s))
    splits = {role: [] for role in counts}
    for sid in order:
        members = sorted(groups[sid], key=lambda t: _rank(seed, t.id))
        for role in counts:
            if len(splits[role]) >= counts[role]:
                continue
            answers = {t.answer for t in splits[role]}
            ranked = [t for t in members if t.answer not in answers]
            ranked += [t for t in members if t.answer in answers]
            for task in ranked:
                if len(splits[role]) >= counts[role]:
                    break
                splits[role].append(task)
            break
    for role, wanted in counts.items():
        if len(splits[role]) != wanted:
            raise RuntimeError(
                f"Could not fill {role} to {wanted} puzzles; enlarge the per-cell pool"
            )
    return splits


def prepare_benchmark_v2(
    out, cells, ood_config, counts=None, cell_counts=None, seed=SEED, pool_per_cell=None
):
    """Generate and freeze a benchmark-v2 directory.

    Returns the manifest. Refuses to overwrite an existing dataset, matching
    the calibration-v1 convention: a new directory means a new freeze.
    """
    counts = dict(counts or DEFAULT_COUNTS)
    cell_counts = dict(cell_counts or {})
    for role, value in counts.items():
        if role not in DEFAULT_COUNTS or type(value) is not int or value < 1:
            raise ValueError(f"Invalid per-cell count for {role!r}: {value!r}")
    for slug, override in cell_counts.items():
        if slug not in {cell_slug(c) for c in cells}:
            raise ValueError(f"Cell-count override for unknown cell: {slug!r}")
        for role, value in override.items():
            if role not in DEFAULT_COUNTS or type(value) is not int or value < 1:
                raise ValueError(f"Invalid count for {slug}:{role}: {value!r}")
    needed = sum(counts[r] for r in ROLE_ORDER)
    if pool_per_cell is None:
        pool_per_cell = max(DEFAULT_POOL_PER_CELL, needed * 2)
    if pool_per_cell < needed:
        raise ValueError("Pool size must cover the per-cell role counts")

    targets = [out / f"{role}.jsonl" for role in STRUCTURAL_ROLES] + [out / "manifest.json"]
    if any(path.exists() for path in targets):
        raise FileExistsError("Refusing to overwrite an existing dataset; use a new output folder")
    out.mkdir(parents=True, exist_ok=True)

    splits = {role: [] for role in STRUCTURAL_ROLES}
    pool_sizes = {}
    for config in cells:
        override = {r: n for r, n in cell_counts.get(cell_slug(config), {}).items()}
        if set(override) - set(ROLE_ORDER):
            raise ValueError("Cell-count overrides apply only to non-OOD roles")
        effective = {
            **{role: counts[role] for role in ROLE_ORDER},
            **override,
        }
        wanted = sum(effective.values())
        pool = generate_pool(config, max(pool_per_cell, wanted * 2), seed, allow_short=True)
        pool_sizes[cell_slug(config)] = len(pool)
        if len(pool) < wanted:
            raise RuntimeError(
                f"Cell {cell_slug(config)} supports only {len(pool)} distinct puzzles "
                f"but {wanted} were requested; lower that cell's counts"
            )
        partition = _partition(pool, effective, seed)
        for role in ROLE_ORDER:
            splits[role].extend(partition[role])
    ood_pool = generate_pool(
        ood_config,
        max(pool_per_cell, counts["test_ood"] * 2),
        seed,
        allow_short=True,
    )
    pool_sizes[cell_slug(ood_config)] = len(ood_pool)
    if len(ood_pool) < counts["test_ood"]:
        raise RuntimeError(
            f"OOD cell {cell_slug(ood_config)} supports only {len(ood_pool)} distinct "
            f"puzzles but {counts['test_ood']} were requested"
        )
    splits["test_ood"].extend(
        _partition(ood_pool, {"test_ood": counts["test_ood"]}, seed)["test_ood"]
    )

    artifacts = {}
    for role in STRUCTURAL_ROLES:
        path = out / f"{role}.jsonl"
        rows = [dict(split=role, **task.to_dict()) for task in splits[role]]
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        artifacts[role] = dict(file=path.name, sha256=digest(path), **descriptions(splits[role]))

    manifest = {
        "schema_version": 1,
        "config": {
            "seed": seed,
            "pool_per_cell": pool_per_cell,
            "pool_sizes": pool_sizes,
            "counts": counts,
            "cell_counts": cell_counts,
            "cells": sorted(cell_slug(c) for c in cells),
            "ood_holdout": [json.loads(ood_config.key)],
        },
        "artifacts": artifacts,
        "train_config_keys": sorted(c.key for c in cells),
        "ood_config_keys": [ood_config.key],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate_benchmark_v2(out)
    return manifest


def validate_benchmark_v2(out):
    """Re-validate a frozen directory end to end; raises on any deviation."""
    benchmarks = Benchmarks.load(out)
    manifest = json.loads((out / "manifest.json").read_text())
    # Benchmarks.load checks only the four standard splits; verify the
    # feedback artifact's checksum and row count against the manifest too.
    entry = manifest["artifacts"]["feedback"]
    feedback_path = out / entry["file"]
    if entry["file"] != "feedback.jsonl" or digest(feedback_path) != entry["sha256"]:
        raise ValueError("Benchmark checksum mismatch: feedback")
    label, feedback_tasks = read_tasks(feedback_path)
    if label != "feedback" or len(feedback_tasks) != entry["count"]:
        raise ValueError("Benchmark split/configuration mismatch: feedback")
    FeedbackSet.load(feedback_path, benchmarks)
    structures = {role: set() for role in STRUCTURAL_ROLES}
    for role in STRUCTURAL_ROLES:
        path = out / manifest["artifacts"][role]["file"]
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            task = Task.from_dict(json.loads(line))
            structures[role].add((task.config.key, structure_id(task)))
    seen = set()
    for role in STRUCTURAL_ROLES:
        if seen & structures[role]:
            raise ValueError(f"Structural leakage involving role {role}")
        seen |= structures[role]
    return True
