"""Check the historical terminal scores against full response text and preserve the raw records."""

import argparse
import hashlib
import itertools
import json
import shutil
import tempfile
from pathlib import Path

from v2_closeout import verified_unpack
from v2_export import ROW_KEYS, read_gz_lines
from v2_transfer_results import write_atomic

from acg_rl.v2.protocol import assistant_prefix, outcome, render, score
from acg_rl.v2.space import load_eval_set


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_checked(source, destination, expected=None):
    fingerprint = digest(source)
    if expected is not None and expected != fingerprint:
        raise ValueError(f"Source digest differs from the historical ledger: {source}")
    if destination.exists():
        if digest(destination) != fingerprint:
            raise ValueError(f"Existing copy differs from its source: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / destination.name
            shutil.copyfile(source, stage)
            if digest(stage) != fingerprint:
                raise ValueError(f"Copy verification failed: {source}")
            stage.replace(destination)
    return dict(bytes=destination.stat().st_size, sha256=fingerprint)


def preserve_production(raw_runs, ledger, raw_out):
    """Keep each finished raw evaluation chunk and each completed trainer's loadable adapter."""
    inventory, status = {}, {}
    for name in json.loads(ledger.read_text())["production"]:
        run = raw_runs / name
        if name.startswith("transfer28-saved-"):
            size = name.split("-")[-1]
            endpoints = [
                run / owner / "eval/transfer"
                for owner in ("base", f"v2-{size}-lr5e5-joint_lr", f"v2-{size}-lr5e5-uniform")
            ]
            training = False
        elif name == "transfer28-parent":
            endpoints = [run / "v2-1.7b-uniform/eval/feedback"]
            training = False
        else:
            endpoints = [run / "eval/final", *sorted((run / "eval").glob("tokens_*"))]
            training = True
        files = [run / "code/GIT.txt"] if (run / "code/GIT.txt").is_file() else []
        for endpoint in endpoints:
            if (endpoint / "summary.json").is_file():
                files.extend(f for f in endpoint.iterdir() if f.is_file() and f.suffix == ".json")
            files.extend(sorted((endpoint / "chunks").glob("*.jsonl.gz")))
        finished = all((d / "summary.json").is_file() for d in endpoints)
        if training and (run / "DONE").is_file():
            files += [
                run / filename
                for filename in (
                    "DONE",
                    "config.json",
                    "train_log.jsonl",
                    "rollouts.jsonl.gz",
                    "final_adapter/adapter_config.json",
                    "final_adapter/adapter_model.safetensors",
                )
            ]
        elif training:
            finished = False
        for f in files:
            rel = f.relative_to(raw_runs)
            inventory[str(rel)] = copy_checked(f, raw_out / rel)
        status[name] = dict(complete=finished, files=len(files))
    raw_out.mkdir(parents=True, exist_ok=True)
    output = dict(
        complete=all(r["complete"] for r in status.values()), runs=status, files=inventory
    )
    write_atomic(raw_out / "inventory.json", json.dumps(output, indent=2) + "\n")
    return output["complete"]


def rescore(raw_runs, bundle, raw_out):
    from transformers import AutoTokenizer

    history = json.loads((bundle / "report.json").read_text())
    inventory, checked, mismatches, templates = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        verified_unpack(bundle, Path(tmp))
        compact = Path(tmp) / "v2"
        panel = load_eval_set(compact / "space/eval_v1.jsonl")
        tasks = {(cell, t.id): t for cell, puzzles in panel.items() for t in puzzles}
        for name, run in history["completed"].items():
            source = raw_runs / name
            model, revision = run["model"], run["revision"]
            if model not in templates:
                tok = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
                templates[model] = dict(
                    revision=revision,
                    template_sha256=hashlib.sha256(
                        json.dumps(tok.chat_template, sort_keys=True).encode()
                    ).hexdigest(),
                    assistant_prefix=assistant_prefix(render(next(iter(tasks.values())), tok)),
                )
            if templates[model]["revision"] != revision:
                raise ValueError(f"Unexpected second model revision for {model}")
            chunks = sorted((source / "eval/final/chunks").glob("*.jsonl.gz"))
            stored = compact / "runs" / name / "eval/final/rows.jsonl.gz"
            raw_rows = itertools.chain.from_iterable(read_gz_lines(c) for c in chunks)
            prefix = templates[model]["assistant_prefix"]
            count = 0
            for raw, archived in zip(raw_rows, read_gz_lines(stored), strict=True):
                if any(raw[k] != archived[k] for k in (*ROW_KEYS, "correct_at_cap")):
                    raise ValueError(f"Raw and compact records differ: {name} {raw['task_id']}")
                task = tasks[raw["cell"], raw["task_id"]]
                scored = score(prefix + raw["text"], task, finished=not raw["capped"])
                evaluated = dict(scored, outcome=outcome(scored))
                differences = {k: [raw[k], v] for k, v in evaluated.items() if raw[k] != v}
                if differences:
                    mismatches.setdefault(name, []).append(
                        dict(task=task.id, sample=raw["sample"], differences=differences)
                    )
                count += 1
            if count != run["checked_final_rows"]:
                raise ValueError(f"Missing text in {name}")
            checked[name] = count
            adapter = source / "final_adapter/adapter_model.safetensors"
            files = [
                *chunks,
                adapter,
                source / "final_adapter/adapter_config.json",
                source / "rollouts.jsonl.gz",
                source / "config.json",
                source / "DONE",
            ]
            for f in files:
                rel = f.relative_to(raw_runs)
                expected = run["adapter_sha256"] if f == adapter else None
                inventory[str(rel)] = copy_checked(f, raw_out / rel, expected)
            print(f"{name}: {count} terminal responses rescored", flush=True)
        for name in history["incomplete"]:
            f = raw_runs / name / "rollouts.jsonl.gz"
            if f.exists():
                rel = f.relative_to(raw_runs)
                inventory[str(rel)] = copy_checked(f, raw_out / rel)
    inventory_path = raw_out / "inventory.json"
    write_atomic(inventory_path, json.dumps(inventory, indent=2) + "\n")
    summary = dict(
        terminal_responses=sum(checked.values()),
        terminal_mismatches=sum(map(len, mismatches.values())),
        fields=[
            "correct",
            "reward",
            "parseable",
            "capped",
            "think_closed",
            "final_code",
            "outcome",
        ],
        mismatches=mismatches,
        by_run=checked,
        templates=templates,
        raw_files=len(inventory),
        raw_bytes=sum(v["bytes"] for v in inventory.values()),
        raw_inventory_sha256=digest(inventory_path),
    )
    write_atomic(bundle / "text-rescore.json", json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-runs", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--bundle", type=Path, help="rescore and preserve the completed historical runs"
    )
    mode.add_argument("--prospective-ledger", type=Path, help="preserve raw production outputs")
    parser.add_argument("--raw-out", type=Path, required=True)
    args = parser.parse_args()
    if args.prospective_ledger:
        if not preserve_production(args.raw_runs, args.prospective_ledger, args.raw_out):
            raise SystemExit(2)
        raise SystemExit(0)
    result = rescore(args.raw_runs, args.bundle, args.raw_out)
    if result["terminal_mismatches"]:
        raise SystemExit(2)
