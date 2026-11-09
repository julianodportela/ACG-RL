"""CPU-only freshness preflight; reads benchmark IDs, never scores final tests."""

import argparse
import json
from pathlib import Path

from acg_rl.curriculum import Benchmarks, preflight_generation
from acg_rl.evaluation import save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--generation-seed", type=int, default=1043)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = preflight_generation(
        Benchmarks.load(args.benchmarks), args.steps * 4, args.generation_seed
    )
    save_report(report, args.out)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
