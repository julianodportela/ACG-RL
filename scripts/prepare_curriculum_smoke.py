"""Prepare a deterministic development subset for GPU integration validation only."""

import argparse
import json
import shutil
from pathlib import Path

from acg_rl.comparison import DEV_SHA256, TRAIN_SHA256
from acg_rl.curriculum import Benchmarks
from acg_rl.data import digest, read_tasks


def prepare(source, target):
    original = Benchmarks.load(source)
    manifest = json.loads((source / "manifest.json").read_text())
    if original.development_sha256 != DEV_SHA256:
        raise ValueError("Expected frozen full development data")
    if digest(source / manifest["artifacts"]["train"]["file"]) != TRAIN_SHA256:
        raise ValueError("Expected frozen training data")
    _, tasks = read_tasks(original.development_path)
    selected = {
        t.id
        for c in original.configs
        for t in sorted((t for t in tasks if t.config == c), key=lambda t: t.id)[:2]
    }
    if len(selected) != 14:
        raise ValueError("Expected two development puzzles from each of seven configurations")
    target.mkdir(parents=True, exist_ok=False)
    for entry in manifest["artifacts"].values():
        shutil.copy2(source / entry["file"], target / entry["file"])
    path = target / manifest["artifacts"]["hard_dev"]["file"]
    raw = original.development_path.read_text().splitlines(keepends=True)
    path.write_text("".join(line for t, line in zip(tasks, raw, strict=True) if t.id in selected))
    manifest["artifacts"]["hard_dev"].update(count=14, sha256=digest(path))
    manifest["validation_only"] = True
    manifest["parent_manifest_sha256"] = original.manifest_sha256
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    Benchmarks.load(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.out)


if __name__ == "__main__":
    main()
