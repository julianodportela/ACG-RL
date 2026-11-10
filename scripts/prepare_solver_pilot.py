"""Freeze balanced, structure-disjoint inputs for solver-pilot-v2 without a model."""

import argparse
import json
from pathlib import Path

from acg_rl.pilot import prepare_data
from acg_rl.protocol import SolverProtocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/solver-pilot-v2"))
    args = parser.parse_args()
    _, _, manifest = prepare_data(args.out, SolverProtocol())
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
