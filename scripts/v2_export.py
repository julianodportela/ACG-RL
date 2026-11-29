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


def read_gz_lines(path, *, allow_incomplete=False):
    with gzip.open(path, "rt") as stream:
        try:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        except (EOFError, json.JSONDecodeError):
            if not allow_incomplete:
                raise


def collect(scratch: Path, *, historical=False):
    """Return {archive path: bytes}."""
    files = {}

    def add_file(src: Path, dest: str):
        if src.is_file():
            files[dest] = src.read_bytes()

    for path in sorted((scratch / "space").glob("*")):
        add_file(path, f"v2/space/{path.name}")
    if historical:
        records = (scratch / "jobs.tsv").read_text().splitlines(keepends=True)
        files["v2/jobs.tsv"] = "".join(
            row for row in records if not row.split("\t")[2].startswith("transfer28-")
        ).encode()
    else:
        add_file(scratch / "jobs.tsv", "v2/jobs.tsv")
        add_file(scratch / "report.json", "v2/report.json")
        for path in sorted((scratch / "analysis").glob("*")):
            add_file(path, f"v2/analysis/{path.name}")
    for run in sorted(p for p in (scratch / "runs").iterdir() if p.is_dir()):
        if historical and not run.name.startswith(("v2-", "screen-", "devel-")):
            continue
        base = f"v2/runs/{run.name}"
        for name in ("config.json", "DONE", "train_log.jsonl", "plan.txt"):
            add_file(run / name, f"{base}/{name}")
        for log in sorted(run.glob("slurm-*.out")) + sorted(run.glob("plan.gpu*.log")):
            add_file(log, f"{base}/logs/{log.name}")
        for snapshot in sorted(run.glob("code-*")):
            add_file(snapshot / "GIT.txt", f"{base}/provenance/{snapshot.name}.GIT.txt")
            if historical:
                hashes = {
                    str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in ("scripts", "src")
                    for p in sorted((snapshot / folder).rglob("*.py"))
                }
                files[f"{base}/provenance/{snapshot.name}.source.json"] = json.dumps(
                    hashes, sort_keys=True
                ).encode()
        if historical and (run / "DONE").exists():
            with (run / "final_adapter/adapter_model.safetensors").open("rb") as stream:
                files[f"{base}/final_adapter.sha256"] = (
                    hashlib.file_digest(stream, "sha256").hexdigest() + "\n"
                ).encode()
        rollouts = run / "rollouts.jsonl.gz"
        if rollouts.exists():
            keep = ("step", "cell", "task_id", "sample", "reward", "outcome", "n_tokens")
            rows = (
                {k: r.get(k) for k in keep}
                for r in read_gz_lines(rollouts, allow_incomplete=not (run / "DONE").exists())
            )
            files[f"{base}/rollout_outcomes.jsonl.gz"] = jsonl_gz(rows)
        eval_dirs = {
            path.parent
            for path in run.glob("**/chunks")
            if path.is_dir() and not any(s.startswith("code") for s in path.relative_to(run).parts)
        }
        for eval_dir in sorted(eval_dirs):
            edest = f"{base}/{eval_dir.relative_to(run)}"
            for name in ("summary.json", "meta.json", "layout.json"):
                add_file(eval_dir / name, f"{edest}/{name}")
            rows = []
            for chunk in sorted((eval_dir / "chunks").glob("*.jsonl.gz")):
                for r in read_gz_lines(chunk):
                    row = {k: r.get(k) for k in ROW_KEYS}
                    row["correct_at_cap"] = r.get("correct_at_cap", {})
                    if "outcome_at_cap" in r:
                        row["outcome_at_cap"] = r["outcome_at_cap"]
                    rows.append(row)
            if rows:
                files[f"{edest}/rows.jsonl.gz"] = jsonl_gz(rows)
    return files


def write_archive(out, files, revision):
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "artifacts.tar.gz"
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name in sorted(files):
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(files[name]), 0, 0o644
                tar.addfile(info, io.BytesIO(files[name]))
    tmp = out / "artifacts.tar.gz.tmp"
    tmp.write_bytes(buffer.getvalue())
    tmp.replace(archive)
    inventory = dict(
        archive=archive.name,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        source_revision=revision,
        files={
            name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            for name, data in sorted(files.items())
        },
    )
    tmp = out / "inventory.json.tmp"
    tmp.write_text(json.dumps(inventory, indent=2) + "\n")
    tmp.replace(out / "inventory.json")
    return archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="e.g. results/v2-2026-11-15")
    p.add_argument("--scratch", type=Path, default=SCRATCH)
    p.add_argument("--historical", action="store_true", help="freeze the November seed-0 cohort")
    args = p.parse_args()
    files = collect(args.scratch, historical=args.historical)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    archive = write_archive(args.out, files, revision)
    figures = args.out / "figures"
    if figures.exists():
        shutil.rmtree(figures)
    if not args.historical:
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
