"""Freeze novel test and feedback puzzles, the paired run order and checkpoint interventions."""

import argparse
import gzip
import hashlib
import json
import random
import tempfile
from pathlib import Path

from acg_rl.v2.space import load_eval_set, make_eval_set, parse_cell, save_eval_set

OOD = ["L2S5NO8", "L2S6RO0", "L3S4NO8", "L3S5RO0", "L4S4RO8", "L4S5NO0"]
ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path("/nfs/roberts/scratch/pi_jks79/yd456/acg-v2")
PANELS = ROOT / "results/v2-transfer-2026-11-28/panels"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ids(panel):
    return {task.id for tasks in panel.values() for task in tasks}


def logged_training_ids(scratch):
    known = set()
    for path in sorted((scratch / "runs").glob("v2-*/rollouts.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            known.update(json.loads(line)["task_id"] for line in stream if line.strip())
    return known


def freeze(scratch, out, prior_ids):
    old_path = scratch / "space/eval_v1.jsonl"
    extrap_path = scratch / "space/extrap_v1.jsonl"
    old, extrap = load_eval_set(old_path), load_eval_set(extrap_path)
    if ids(extrap) & (prior_ids | ids(old)):
        raise ValueError("Extrapolation puzzle already used")
    known = prior_ids | ids(old) | ids(extrap)
    cells = [parse_cell(name) for name in OOD]
    fresh = make_eval_set(cells, 24, 2026112801, exclude_ids=known)
    feedback = make_eval_set(cells, 12, 2026112802, exclude_ids=known | ids(fresh))
    if set(fresh) & set(extrap):
        raise ValueError("Test panels share a cell label")
    sets = {
        "transfer": ({**fresh, **extrap}, "fresh held-out combinations and frozen extrap_v1"),
        "feedback": (feedback, "development feedback shared across checkpoint interventions"),
    }
    parent = scratch / "runs/v2-1.7b-uniform"
    config = json.loads((parent / "config.json").read_text())
    scores = json.loads((parent / "eval/final/summary.json").read_text())["cells"]
    strata = {"easy": [], "frontier": [], "hard": []}
    for name in sorted(config["train_cells"]):
        p = scores[name]["acc_at_cap"]["12288"]
        if p >= 0.8:
            strata["easy"].append(name)
        elif p <= 0.2:
            strata["hard"].append(name)
        elif 0.35 <= p <= 0.65:
            strata["frontier"].append(name)
    if min(map(len, strata.values())) < 2:
        raise ValueError("Each intervention needs multiple training cells")
    rng = random.Random(2026112803)
    replication = [(m, a) for m in ("8b", "14b") for a in ("uniform", "joint_lr")]
    rng.shuffle(replication)
    blocks = []
    for seed in (11, 29):
        order = sorted(strata)
        rng.shuffle(order)
        blocks.extend([seed, arm] for arm in order)
    manifest = dict(
        old_sha256=sha(old_path),
        extrap_sha256=sha(extrap_path),
        prior_unique_ids=len(prior_ids),
        prior_ids_sha256=hashlib.sha256("\n".join(sorted(prior_ids)).encode()).hexdigest(),
        fresh_cells=OOD,
        extrap_cells=sorted(extrap),
        seeds={"test": 2026112801, "feedback": 2026112802},
        ancestry={
            "run": parent.name,
            "checkpoint": sha(parent / "ckpt/adapter/adapter_model.safetensors"),
            "final": sha(parent / "final_adapter/adapter_model.safetensors"),
            "optimizer": sha(parent / "ckpt/optimizer.pt"),
            "state": sha(parent / "ckpt/state.json"),
        },
        strata=strata,
        replication_order=replication,
        replication_seed=1,
        block_order=blocks,
        block_budget=8_000_000,
        protected={},
    )
    if manifest["ancestry"]["checkpoint"] != manifest["ancestry"]["final"]:
        raise ValueError("Pre-intervention evaluation and fork point differ")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "panels"
        stage.mkdir()
        for name, (panel, description) in sets.items():
            manifest["protected"][name] = save_eval_set(
                panel,
                stage / f"{name}.jsonl",
                dict(description=description, puzzles=sum(map(len, panel.values()))),
            )
        (stage / "design.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if out.exists():
            if {p.name: sha(p) for p in stage.iterdir()} != {p.name: sha(p) for p in out.iterdir()}:
                raise ValueError(f"Frozen design at {out} differs")
        else:
            stage.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--out", type=Path, default=PANELS)
    parser.add_argument("--prior-ids", type=Path, help="cached unique IDs from historical rollouts")
    args = parser.parse_args()
    prior = (
        set(json.loads(args.prior_ids.read_text()))
        if args.prior_ids
        else logged_training_ids(args.scratch)
    )
    print(json.dumps(freeze(args.scratch, args.out, prior), indent=2))
