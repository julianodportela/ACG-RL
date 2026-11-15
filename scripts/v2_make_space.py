"""Freeze the v2 task grid and its held-out evaluation set (CPU only)."""

import argparse
import json
import time
from pathlib import Path

from acg_rl.v2.space import (
    cell_name,
    code_space_size,
    make_eval_set,
    make_grid,
    parse_cell,
    save_eval_set,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-cell", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261115)
    p.add_argument("--lengths", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--symbols", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--overlaps", type=float, nargs="+", default=[0.0, 0.8])
    p.add_argument("--max-clues", type=int, default=12)
    p.add_argument("--cells", nargs="*", help="explicit cell names instead of the full grid")
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.cells:
        cells = [parse_cell(name, args.max_clues) for name in args.cells]
    else:
        cells = make_grid(args.lengths, args.symbols, (True, False), args.overlaps, args.max_clues)
    started = time.monotonic()
    eval_set = make_eval_set(cells, args.per_cell, args.seed)
    meta = dict(
        cells=[cell_name(c) for c in cells],
        code_space={cell_name(c): code_space_size(c) for c in cells},
        per_cell=args.per_cell,
        seed=args.seed,
        max_clues=args.max_clues,
        mean_clues={
            name: sum(len(t.clues) for t in tasks) / len(tasks) for name, tasks in eval_set.items()
        },
    )
    digest = save_eval_set(eval_set, args.out, meta)
    print(
        json.dumps(
            dict(
                cells=len(cells),
                puzzles=sum(map(len, eval_set.values())),
                sha256=digest,
                seconds=round(time.monotonic() - started, 1),
            )
        )
    )


if __name__ == "__main__":
    main()
