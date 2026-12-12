#!/usr/bin/python3.11
"""Copy the collectors' verified evidence from Bouchet scratch into durable project storage."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path


def preserve(source, destination):
    inventory = json.loads((source / "inventory.json").read_text())
    archive = source / inventory["archive"]
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != inventory["archive_sha256"]:
            raise ValueError(f"Archive digest mismatch in {source}")
    keep = ["results.json", "results.md", "accounting.tsv"]
    with tarfile.open(archive, "r:gz") as tar:
        for name in keep:
            member = f"study/{name}"
            expected = inventory["files"][member]["sha256"]
            with tar.extractfile(member) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Archived {member} digest mismatch")
            if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"External {name} differs from the archived copy")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        for name in [*keep, archive.name, "inventory.json"]:
            path = Path(temp) / name
            shutil.copyfile(source / name, path)
            path.replace(destination / name)
    complete = json.loads((destination / "results.json").read_text())["complete"]
    print(f"{destination}: saved {inventory['archive_sha256']}, complete={complete}", flush=True)
    return complete


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    status = []
    for label, source in (("primary", "analysis"), ("direct", "analysis-direct")):
        try:
            status.append(preserve(args.study / source, args.out / label))
        except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
            print(f"{label}: {exc}", flush=True)
            status.append(False)
    if not all(status):
        raise SystemExit(2)
