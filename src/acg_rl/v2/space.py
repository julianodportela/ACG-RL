"""Multi-attribute Mastermind task space, frozen held-out evaluation sets and a training stream.

A cell is a TaskConfig. Task IDs ignore generation-only knobs (overlap, max_clues), so cells
that differ only in overlap can emit the same puzzle; exclusion is therefore global by ID.
"""

import hashlib
import json
import math
import random
from pathlib import Path

from acg_rl.tasks import Task, TaskConfig, generate

ATTRIBUTES = ("length", "symbols", "repeats", "overlap")


def code_space_size(config: TaskConfig) -> int:
    if config.repeats:
        return config.symbols**config.length
    return math.perm(config.symbols, config.length)


def cell_name(config: TaskConfig) -> str:
    return (
        f"L{config.length}S{config.symbols}{'R' if config.repeats else 'N'}"
        f"O{round(config.overlap * 10)}"
    )


def parse_cell(name: str, max_clues: int = 12) -> TaskConfig:
    # Format: L<length>S<symbols><R|N>O<overlap*10>
    length = int(name[1 : name.index("S")])
    symbols = int(name[name.index("S") + 1 : name.index("O") - 1])
    repeats = name[name.index("O") - 1] == "R"
    overlap = int(name[name.index("O") + 1 :]) / 10
    config = TaskConfig(
        length=length, symbols=symbols, repeats=repeats, max_clues=max_clues, overlap=overlap
    )
    if cell_name(config) != name:
        raise ValueError(f"Unparseable cell name: {name}")
    return config


def make_grid(
    lengths=(2, 3, 4),
    symbols=(3, 4, 5, 6),
    repeats=(True, False),
    overlaps=(0.0, 0.8),
    max_clues: int = 12,
    min_codes: int = 9,
) -> list[TaskConfig]:
    """Legal cells; drops code spaces below min_codes (tiny supports cannot hold out data)."""
    cells = []
    for length in lengths:
        for count in symbols:
            for repeat in repeats:
                if not repeat and length > count:
                    continue
                for overlap in overlaps:
                    config = TaskConfig(
                        length=length,
                        symbols=count,
                        repeats=repeat,
                        max_clues=max_clues,
                        overlap=overlap,
                    )
                    if code_space_size(config) >= min_codes:
                        cells.append(config)
    return cells


def seed_of(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def make_eval_set(
    cells, per_cell: int, seed: int, max_attempts: int = 5000, *, exclude_ids=()
) -> dict:
    """Deterministic, globally unique held-out puzzles per cell."""
    used, out = set(exclude_ids), {}
    for config in cells:
        tasks = []
        for attempt in range(max_attempts):
            if len(tasks) == per_cell:
                break
            try:
                task = generate(config, seed_of(seed, "eval", cell_name(config), attempt))
            except RuntimeError:
                continue
            if task.id in used:
                continue
            used.add(task.id)
            tasks.append(task)
        if len(tasks) < per_cell:
            raise RuntimeError(f"Only {len(tasks)} unique eval puzzles for {cell_name(config)}")
        out[cell_name(config)] = tasks
    return out


def save_eval_set(eval_set: dict, path: Path, meta: dict) -> str:
    rows = [
        json.dumps(dict(cell=name, **task.to_dict()), sort_keys=True)
        for name, tasks in eval_set.items()
        for task in tasks
    ]
    path.write_text("\n".join(rows) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".meta.json").write_text(json.dumps(dict(meta, sha256=digest), indent=2))
    return digest


def load_eval_set(path: Path, cells=None) -> dict:
    out: dict[str, list[Task]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name = row.pop("cell")
        if cells is not None and name not in cells:
            continue
        out.setdefault(name, []).append(Task.from_dict(row))
    return out


class TaskStream:
    """Fresh training puzzles; never emits a held-out evaluation ID. Training repeats allowed."""

    def __init__(self, exclude_ids, seed: int):
        self.exclude = set(exclude_ids)
        self.rng = random.Random(seed)

    def next(self, config: TaskConfig, attempts: int = 4000) -> Task:
        for _ in range(attempts):
            try:
                task = generate(config, self.rng.getrandbits(63))
            except RuntimeError:
                continue
            if task.id not in self.exclude:
                return task
        raise RuntimeError(f"No non-held-out puzzle for {cell_name(config)}")

    def state_dict(self):
        return {"rng": self.rng.getstate()}

    def load_state_dict(self, state):
        version, internal, gauss = state["rng"]
        self.rng.setstate((version, tuple(internal), gauss))
