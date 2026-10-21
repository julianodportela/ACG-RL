"""Materialize the predeclared five-configuration training subset."""

import argparse
import json
from pathlib import Path

from acg_rl.comparison import prepare_active5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_active5(args.data, args.out), indent=2))


if __name__ == "__main__":
    main()
