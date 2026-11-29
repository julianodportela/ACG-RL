"""Freeze a benchmark-v2 directory: five structure-disjoint roles over selected cells."""

import argparse
import json
from pathlib import Path

from acg_rl.benchmark_v2 import (
    DEFAULT_COUNTS,
    DEFAULT_POOL_PER_CELL,
    SEED,
    prepare_benchmark_v2,
    resolve_cells,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", required=True, help="Cell slugs, e.g. l2-s4-rep")
    parser.add_argument("--ood-cell", default="l3-s4-rep", help="Held-out cell slug")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--pool-per-cell", type=int, default=DEFAULT_POOL_PER_CELL)
    for role, default in DEFAULT_COUNTS.items():
        parser.add_argument(
            f"--{role.replace('_', '-')}-per-cell",
            type=int,
            default=default,
            dest=f"count_{role}",
        )
    parser.add_argument(
        "--cell-counts",
        type=json.loads,
        default={},
        metavar="JSON",
        help='Per-cell role overrides, e.g. {"l3-s3-norep": {"train": 8, "feedback": 4}}',
    )
    args = parser.parse_args()

    cells, ood_config = resolve_cells(args.cells, args.ood_cell)
    counts = {role: getattr(args, f"count_{role}") for role in DEFAULT_COUNTS}
    manifest = prepare_benchmark_v2(
        args.out,
        cells,
        ood_config,
        counts=counts,
        cell_counts=args.cell_counts,
        seed=args.seed,
        pool_per_cell=args.pool_per_cell,
    )
    print(
        json.dumps({r: manifest["artifacts"][r]["count"] for r in manifest["artifacts"]}, indent=2)
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
