import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from acg_rl.v2.engine import _score_row
from acg_rl.v2.space import load_eval_set, make_eval_set, parse_cell, save_eval_set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v2_train import bounded_batch, fork_source, trial_inputs  # noqa: E402
from v2_transfer_design import PANELS, ids  # noqa: E402


def test_frozen_design_matches_bytes_and_run_units():
    manifest = json.loads((PANELS / "design.json").read_text())
    for name, expected in manifest["protected"].items():
        assert hashlib.sha256((PANELS / f"{name}.jsonl").read_bytes()).hexdigest() == expected
    test, dev = [load_eval_set(PANELS / f"{k}.jsonl") for k in ("transfer", "feedback")]
    assert len(ids(test)) == 384 and len(ids(dev)) == 72 and not ids(test) & ids(dev)
    assert len(set(manifest["fresh_cells"]) & set(manifest["extrap_cells"])) == 0
    assert all(len(items) == 24 for items in test.values())
    assert all(len(items) == 12 for items in dev.values())
    assert len({tuple(item) for item in manifest["replication_order"]}) == 4
    assert sorted(manifest["block_order"]) == [
        [seed, arm] for seed in (11, 29) for arm in ("easy", "frontier", "hard")
    ]
    strata = manifest["strata"]
    assert len(set().union(*strata.values())) == sum(map(len, strata.values()))
    assert not set().union(*strata.values()) & set(manifest["fresh_cells"])


def test_exclusions_without_replacement_and_protected_training_cells(tmp_path):
    grid = [parse_cell(n) for n in ("L2S4NO0", "L2S4NO8")]
    old = make_eval_set(grid, 3, 17)
    # Same seed forces actual collisions with the earlier deterministic sequence.
    fresh = make_eval_set(grid, 3, 17, exclude_ids=ids(old))
    dev = make_eval_set(grid, 3, 17, exclude_ids=ids(old) | ids(fresh))
    paths = [tmp_path / f"{n}.jsonl" for n in ("old", "fresh", "dev")]
    for panel, path in zip((old, fresh, dev), paths, strict=True):
        save_eval_set(panel, path, {})
    args = SimpleNamespace(
        eval_set=paths[0],
        final_set=paths[1],
        feedback_set=paths[2],
        ood_cells=["L2S4NO8"],
        cells=None,
        exclude_set=[],
        eval_token_interval=50,
    )
    cells, excluded, final, feedback, _ = trial_inputs(args)
    assert cells == [grid[0]] and ids(final) == ids(fresh) and ids(feedback) == ids(dev)
    assert len(excluded) == 18
    args.cells = ["L2S4NO8"]
    with pytest.raises(ValueError, match="training cell"):
        trial_inputs(args)
    args.cells = None
    save_eval_set(old, paths[2], {})
    with pytest.raises(ValueError, match="share a puzzle"):
        trial_inputs(args)


def test_budget_bound_preserves_groups_and_batches():
    def draw(count, offset):
        return [(None, None, {"completions": [(range(4), "", True)] * 2}) for _ in range(count)]

    for remaining in range(1, 155):
        batch = bounded_batch(16, remaining, 10, draw)
        assert len(batch) == min(16, (remaining + 7) // 8)
        assert len(batch) * 8 < remaining + 10


def test_prefix_retains_parseable_answers_and_corrected_answers():
    class Tokenizer:
        @staticmethod
        def decode(tokens, **kwargs):
            return "".join(tokens)

    task = make_eval_set([parse_cell("L2S4RO0")], 1, 7)["L2S4RO0"][0]
    right = " ".join(map(str, task.answer))
    wrong = "0 0" if right != "0 0" else "1 1"
    start = "<think>reason"
    middle = start + f"</think><answer>{wrong}</answer>"
    end = middle + f"<answer>{right}</answer>"
    caps = [len(start), len(middle), len(end)]
    row = _score_row(task, "L2S4RO0", 0, list(end), end, False, Tokenizer(), caps)
    assert row["outcome_at_cap"] == dict(
        zip(map(str, caps), ("capped", "wrong", "correct"), strict=True)
    )
    assert row["correct"] and row["capped"]


def test_fork_rejects_changed_optimizer(tmp_path):
    parent = tmp_path / "parent"
    (parent / "ckpt/adapter").mkdir(parents=True)
    (parent / "final_adapter").mkdir()
    cfg = dict(model="m", revision="r", lora_r=8, lora_alpha=16, lr=0.1)
    (parent / "config.json").write_text(json.dumps(cfg))
    (parent / "DONE").write_text('{"step": 1}')
    files = {
        "checkpoint": "ckpt/adapter/adapter_model.safetensors",
        "final": "final_adapter/adapter_model.safetensors",
        "optimizer": "ckpt/optimizer.pt",
        "state": "ckpt/state.json",
    }
    expected = {}
    for key, filename in files.items():
        path = parent / filename
        path.write_bytes((parent / "DONE").read_bytes() if key == "state" else b"abc")
        expected[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = tmp_path / "design.json"
    manifest.write_text(json.dumps({"ancestry": dict(expected, run="parent")}))
    args = SimpleNamespace(**cfg, init_run=parent, init_manifest=manifest)
    assert fork_source(args) == parent / "ckpt"
    (parent / "ckpt/optimizer.pt").write_bytes(b"xyz")
    with pytest.raises(ValueError, match="content"):
        fork_source(args)
