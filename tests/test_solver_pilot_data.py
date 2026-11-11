import importlib.util
import json
from pathlib import Path

import pytest

from acg_rl.data import digest
from acg_rl.focused_calibration import structure_id
from acg_rl.pilot import load_data, prepare_data, reachable_tasks
from acg_rl.protocol import SolverProtocol

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_solver_pilot", ROOT / "scripts/run_solver_pilot.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_reachable_support_and_structure_disjoint_balanced_splits(tmp_path):
    protocol = SolverProtocol()
    splits, monitor, manifest = prepare_data(tmp_path / "data", protocol)
    assert len(reachable_tasks()) == 537
    assert [len(splits[k]) for k in ("train", "dev", "test")] == [252, 36, 72]
    assert len(monitor) == 18 and {t.id for t in monitor} <= {t.id for t in splits["dev"]}
    for a in splits:
        assert not {t.id for t in splits[a]} & set(manifest["support"]["excluded_ids"])
        for b in splits:
            if a != b:
                assert not {structure_id(t) for t in splits[a]} & {
                    structure_id(t) for t in splits[b]
                }
    assert [
        set(manifest["artifacts"][s]["per_secret"].values()) for s in ("train", "dev", "test")
    ] == [{28}, {4}, {8}]
    assert load_data(tmp_path / "data", protocol) == (splits, monitor, manifest)


def test_modified_holdout_cannot_be_blessed_by_updating_checksum(tmp_path):
    path = tmp_path / "data"
    protocol = SolverProtocol()
    prepare_data(path, protocol)
    train = (path / "train.jsonl").read_text().splitlines()
    dev = (path / "dev.jsonl").read_text().splitlines()
    train_row, dev_row = json.loads(train[0]), json.loads(dev[0])
    train[0] = json.dumps(dict(dev_row, split="train"))
    dev[0] = json.dumps(dict(train_row, split="dev"))
    for split, rows in (("train", train), ("dev", dev)):
        (path / f"{split}.jsonl").write_text("\n".join(rows) + "\n")
    manifest = json.loads((path / "manifest.json").read_text())
    for split in ("train", "dev"):
        manifest["artifacts"][split]["sha256"] = digest(path / f"{split}.jsonl")
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_data(path, protocol)


def test_prepare_only_never_builds_model_or_scores_test(tmp_path, monkeypatch):
    out, data = tmp_path / "out", tmp_path / "data"
    monkeypatch.setattr(
        "sys.argv",
        ["pilot", "--preflight", "--prepare-only", "--out", str(out), "--data-root", str(data)],
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU preparation must not run a GPU model")

    monkeypatch.setattr(runner, "run_gpu", forbidden)
    runner.main()
    plan = json.loads((out / "plan.json").read_text())
    assert plan["requested_optimizer_updates"] == 1
    assert plan["final_tests_scored"] is False
    assert plan["manifest"]["artifacts"]["test"]["count"] == 72


def test_train_requires_explicit_walltime_and_test_requires_adapter(tmp_path, monkeypatch):
    for flags in (["--train"], ["--final-test", "--max-seconds", "100"]):
        monkeypatch.setattr("sys.argv", ["pilot", *flags, "--out", str(tmp_path / "out")])
        with pytest.raises(SystemExit) as error:
            runner.main()
        assert error.value.code == 2


def test_default_learning_plan_freezes_ten_updates_and_the_new_protocol(tmp_path, monkeypatch):
    from acg_rl.learning_protocol import LearningProtocol

    out, data = tmp_path / "out", tmp_path / "data"
    monkeypatch.setattr(
        "sys.argv",
        ["pilot", "--train", "--prepare-only", "--out", str(out), "--data-root", str(data)],
    )
    runner.main()
    plan = json.loads((out / "plan.json").read_text())
    assert plan["requested_optimizer_updates"] == 10
    assert plan["config"]["evaluation_steps"] == [5]
    assert plan["config"]["max_training_completion_tokens"] == 10 * 16 * 8192
    assert plan["protocol_sha256"] == LearningProtocol().sha256
    assert not plan["final_tests_scored"]
    old, _, _ = prepare_data(tmp_path / "old", SolverProtocol())
    new, _, _ = load_data(data, LearningProtocol())
    assert {split: [t.id for t in tasks] for split, tasks in old.items()} == {
        split: [t.id for t in tasks] for split, tasks in new.items()
    }
