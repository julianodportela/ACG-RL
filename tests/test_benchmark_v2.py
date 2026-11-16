import json

import pytest

from acg_rl.benchmark_v2 import (
    generate_pool,
    prepare_benchmark_v2,
    resolve_cells,
    validate_benchmark_v2,
)
from acg_rl.curriculum import Benchmarks, FeedbackSet
from acg_rl.data import read_tasks
from acg_rl.focused_calibration import structure_id
from acg_rl.screen import cell_slug


def _cells(slugs):
    known = {cell_slug(c): c for c in __import__("acg_rl.screen", fromlist=["x"]).screen_cells()}
    return [known[s] for s in slugs]


def test_resolve_cells_rejects_unknown_duplicate_and_ood_overlap():
    cells, ood = resolve_cells(["l2-s3-rep"], "l3-s4-rep")
    assert [cell_slug(c) for c in cells] == ["l2-s3-rep"] and cell_slug(ood) == "l3-s4-rep"
    with pytest.raises(ValueError, match="Unknown cell"):
        resolve_cells(["l9-s9-rep"], "l3-s4-rep")
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_cells(["l2-s3-rep", "l2-s3-rep"], "l3-s4-rep")
    with pytest.raises(ValueError, match="OOD"):
        resolve_cells(["l3-s4-rep"], "l3-s4-rep")


def test_prepare_benchmark_v2_loads_and_is_structure_disjoint(tmp_path):
    out = tmp_path / "v2"
    manifest = prepare_benchmark_v2(
        out,
        _cells(["l2-s3-rep", "l2-s4-norep"]),
        _cells(["l3-s4-rep"])[0],
        counts={"train": 8, "hard_dev": 4, "feedback": 4, "test_id": 4, "test_ood": 4},
        seed=11,
        pool_per_cell=40,
    )
    benchmarks = Benchmarks.load(out)
    assert len(benchmarks.configs) == 2 and benchmarks.ood_keys == {_cells(["l3-s4-rep"])[0].key}
    assert manifest["artifacts"]["train"]["count"] == 16
    label, feedback_tasks = read_tasks(out / "feedback.jsonl")
    assert label == "feedback" and len(feedback_tasks) == 8
    FeedbackSet.load(out / "feedback.jsonl", benchmarks)
    seen = set()
    for role in ("train", "hard_dev", "feedback", "test_id", "test_ood"):
        _, tasks = read_tasks(out / f"{role}.jsonl")
        structures = {(t.config.key, structure_id(t)) for t in tasks}
        assert not seen & structures
        seen |= structures


def test_prepare_benchmark_v2_is_deterministic_and_refuses_overwrite(tmp_path):
    kwargs = dict(
        counts={"train": 4, "hard_dev": 2, "feedback": 2, "test_id": 2, "test_ood": 2},
        seed=5,
        pool_per_cell=20,
    )
    first = tmp_path / "a"
    second = tmp_path / "b"
    prepare_benchmark_v2(first, _cells(["l2-s3-rep"]), _cells(["l3-s4-rep"])[0], **kwargs)
    prepare_benchmark_v2(second, _cells(["l2-s3-rep"]), _cells(["l3-s4-rep"])[0], **kwargs)
    for name in ("train", "hard_dev", "feedback", "test_id", "test_ood"):
        assert (first / f"{name}.jsonl").read_bytes() == (second / f"{name}.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        prepare_benchmark_v2(first, _cells(["l2-s3-rep"]), _cells(["l3-s4-rep"])[0], **kwargs)


def test_cell_counts_override_and_support_exhaustion(tmp_path):
    counts = {"train": 8, "hard_dev": 4, "feedback": 4, "test_id": 4, "test_ood": 4}
    # l3-s3-norep has 24 puzzles in only 2 clue structures, so four
    # structure-disjoint roles cannot be filled no matter the counts.
    with pytest.raises(RuntimeError, match="Could not fill"):
        prepare_benchmark_v2(
            tmp_path / "v2",
            _cells(["l3-s3-norep"]),
            _cells(["l3-s4-rep"])[0],
            counts=counts,
            seed=11,
            pool_per_cell=60,
        )
    with pytest.raises(ValueError, match="unknown cell"):
        prepare_benchmark_v2(
            tmp_path / "v3",
            _cells(["l2-s3-rep"]),
            _cells(["l3-s4-rep"])[0],
            counts=counts,
            cell_counts={"l9-s9-rep": {"train": 2}},
            seed=11,
            pool_per_cell=20,
        )


def test_validate_benchmark_v2_runs_on_frozen_dir(tmp_path):
    out = tmp_path / "v2"
    prepare_benchmark_v2(
        out,
        _cells(["l2-s3-rep"]),
        _cells(["l3-s4-rep"])[0],
        counts={"train": 4, "hard_dev": 2, "feedback": 2, "test_id": 2, "test_ood": 2},
        seed=3,
        pool_per_cell=20,
    )
    assert validate_benchmark_v2(out) is True
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"]["pool_sizes"]

    # A tampered feedback file must fail checksum/count validation.
    lines = (out / "feedback.jsonl").read_text().splitlines()
    (out / "feedback.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="feedback"):
        validate_benchmark_v2(out)


def test_manifest_records_cell_count_overrides(tmp_path):
    out = tmp_path / "v2"
    overrides = {"l2-s3-rep": {"train": 6}}
    prepare_benchmark_v2(
        out,
        _cells(["l2-s3-rep"]),
        _cells(["l3-s4-rep"])[0],
        counts={"train": 4, "hard_dev": 2, "feedback": 2, "test_id": 2, "test_ood": 2},
        cell_counts=overrides,
        seed=3,
        pool_per_cell=20,
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"]["cell_counts"] == overrides
    assert manifest["artifacts"]["train"]["count"] == 6


def test_generate_pool_bounds_and_determinism():
    config = _cells(["l2-s3-rep"])[0]
    a = generate_pool(config, 10, 9)
    b = generate_pool(config, 10, 9)
    assert [t.id for t in a] == [t.id for t in b] and len(a) == 10
