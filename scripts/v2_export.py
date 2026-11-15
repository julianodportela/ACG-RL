"""Bundle the v2 experiment artifacts into a checksummed archive for the repository.

Keeps everything needed to re-run the analyses without the GPU outputs that do not belong in
git. Per run it keeps config, training log, Slurm and plan logs, code provenance (GIT.txt),
evaluation summaries, and compact per-sample tables (no completion text) for every rollout
and every evaluation. It leaves out LoRA checkpoints, adapters and raw completion text, which
stay on the cluster scratch space. Writes artifacts.tar.gz, inventory.json and figures/.
"""

import argparse
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-v2")
ROOT = Path(__file__).resolve().parents[1]
ROW_KEYS = ("cell", "task_id", "sample", "correct", "outcome", "n_tokens", "capped")


def jsonl_gz(rows):
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True) + "\n").encode())
    return buffer.getvalue()


def read_gz_lines(path):
    rows = []
    with gzip.open(path, "rt") as stream:
        try:
            for line in stream:
                if line.strip():
                    rows.append(json.loads(line))
        except (EOFError, json.JSONDecodeError):  # still being appended by a live run
            pass
    return rows


def collect(scratch: Path):
    """Return {archive path: bytes}."""
    files = {}

    def add_file(src: Path, dest: str):
        if src.is_file():
            files[dest] = src.read_bytes()

    for path in sorted((scratch / "space").glob("*")):
        add_file(path, f"v2/space/{path.name}")
    add_file(scratch / "jobs.tsv", "v2/jobs.tsv")
    add_file(scratch / "report.json", "v2/report.json")
    for path in sorted((scratch / "analysis").glob("*")):
        add_file(path, f"v2/analysis/{path.name}")
    for run in sorted(p for p in (scratch / "runs").iterdir() if p.is_dir()):
        base = f"v2/runs/{run.name}"
        for name in ("config.json", "DONE", "train_log.jsonl", "plan.txt"):
            add_file(run / name, f"{base}/{name}")
        for log in sorted(run.glob("slurm-*.out")) + sorted(run.glob("plan.gpu*.log")):
            add_file(log, f"{base}/logs/{log.name}")
        for snapshot in sorted(run.glob("code-*")):
            add_file(snapshot / "GIT.txt", f"{base}/provenance/{snapshot.name}.GIT.txt")
        rollouts = run / "rollouts.jsonl.gz"
        if rollouts.exists():
            keep = ("step", "cell", "task_id", "sample", "reward", "outcome", "n_tokens")
            rows = [{k: r.get(k) for k in keep} for r in read_gz_lines(rollouts)]
            files[f"{base}/rollout_outcomes.jsonl.gz"] = jsonl_gz(rows)
        for eval_dir in (
            sorted(p for p in (run / "eval").glob("*") if p.is_dir())
            if (run / "eval").exists()
            else []
        ):
            edest = f"{base}/eval/{eval_dir.name}"
            for name in ("summary.json", "meta.json", "layout.json"):
                add_file(eval_dir / name, f"{edest}/{name}")
            rows = []
            for chunk in sorted((eval_dir / "chunks").glob("*.jsonl.gz")):
                for r in read_gz_lines(chunk):
                    row = {k: r.get(k) for k in ROW_KEYS}
                    row["correct_at_cap"] = r.get("correct_at_cap", {})
                    rows.append(row)
            if rows:
                files[f"{edest}/rows.jsonl.gz"] = jsonl_gz(rows)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="e.g. results/v2-2026-11-15")
    p.add_argument("--scratch", type=Path, default=SCRATCH)
    args = p.parse_args()
    files = collect(args.scratch)
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "artifacts.tar.gz"
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name in sorted(files):
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(files[name]), 0, 0o644
                tar.addfile(info, io.BytesIO(files[name]))
    archive.write_bytes(buffer.getvalue())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inventory = dict(
        archive=archive.name,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        source_revision=revision,
        files={
            name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            for name, data in sorted(files.items())
        },
    )
    (args.out / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    figures = args.out / "figures"
    if figures.exists():
        shutil.rmtree(figures)
    figures.mkdir()
    for png in sorted((args.scratch / "figures").glob("*.png")):
        shutil.copyfile(png, figures / png.name)
    total = sum(len(d) for d in files.values())
    print(
        f"{len(files)} files ({total / 2**20:.1f} MiB raw) -> {archive} "
        f"({archive.stat().st_size / 2**20:.1f} MiB), {len(list(figures.glob('*.png')))} figures"
    )


if __name__ == "__main__":
    main()
