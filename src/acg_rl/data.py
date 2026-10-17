"""Reproducible train, selector-development, and untouched final-test splits."""

import hashlib
import itertools
import json
from pathlib import Path

from acg_rl.tasks import Task, TaskConfig, generate


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tasks(path: Path) -> tuple[str, list[Task]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({r["split"] for r in rows}) != 1:
        raise ValueError("Dataset must contain exactly one nonempty split")
    tasks = [Task.from_dict(row) for row in rows]
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("Duplicate puzzles in dataset")
    return rows[0]["split"], tasks


def prepare(config_path: Path, out: Path) -> dict:
    config = json.loads(config_path.read_text())
    count = config["samples_per_config"]
    if count < 1:
        raise ValueError("samples_per_config must be positive")
    grid = config["grid"]
    configs = [
        TaskConfig(**dict(zip(grid, values, strict=True)))
        for values in itertools.product(*grid.values())
    ]
    held_out = {TaskConfig(**row).key for row in config["ood_holdout"]}
    if not held_out or not held_out < {c.key for c in configs}:
        raise ValueError("OOD configurations must be a nonempty proper subset of the grid")
    train_configs = [c for c in configs if c.key not in held_out]
    split_configs = {
        "train": train_configs,
        "hard_dev": [c for c in train_configs if c.length >= config["hard_min_length"]],
        "test_id": train_configs,
        "test_ood": [c for c in configs if c.key in held_out],
    }
    if any(not items for items in split_configs.values()):
        raise ValueError("Every split must contain configurations")
    out.mkdir(parents=True, exist_ok=True)
    targets = [out / f"{split}.jsonl" for split in split_configs] + [out / "manifest.json"]
    if any(path.exists() for path in targets):
        raise FileExistsError("Refusing to overwrite an existing dataset; use a new output folder")
    used: set[str] = set()
    artifacts = {}
    for split, items in split_configs.items():
        rows = []
        for task_config in items:
            for index in range(count):
                for attempt in range(100):
                    key = f"{config['seed']}:{split}:{task_config.key}:{index}:{attempt}"
                    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
                    task = generate(task_config, seed)
                    if task.id not in used:
                        break
                else:
                    raise RuntimeError("Unable to create disjoint splits; enlarge the task space")
                used.add(task.id)
                rows.append({"split": split, "generation_seed": seed, **task.to_dict()})
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        artifacts[split] = {"file": path.name, "count": len(rows), "sha256": digest(path)}
    manifest = {
        "schema_version": 1,
        "config": config,
        "artifacts": artifacts,
        "train_config_keys": [c.key for c in train_configs],
        "ood_config_keys": sorted(held_out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
