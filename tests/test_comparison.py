import copy
import json
import tarfile
from pathlib import Path

import pytest

from acg_rl.comparison import (
    DEV_SHA256,
    EXCLUDED_KEYS,
    PROTOCOL_FIELDS,
    compare_control,
    prepare_active5,
    summarize_pair,
)
from acg_rl.data import read_tasks
from acg_rl.evaluation import evaluate, oracle


@pytest.fixture
def frozen_train(tmp_path):
    archive = (
        Path(__file__).resolve().parents[1] / "results/calibration-2026-10-18/artifacts.tar.gz"
    )
    with tarfile.open(archive) as stream:
        raw = stream.extractfile("data/calibration-v1/train.jsonl").read()
    path = tmp_path / "train.jsonl"
    path.write_bytes(raw)
    return path


def test_subset_preserves_rows_and_exact_predeclared_exclusions(frozen_train, tmp_path):
    out = tmp_path / "active5"
    manifest = prepare_active5(frozen_train, out)
    split, tasks = read_tasks(out / "train.jsonl")
    assert split == "train" and len(tasks) == 40
    assert {t.config.key for t in tasks}.isdisjoint(EXCLUDED_KEYS)
    assert len({t.config.key for t in tasks}) == 5
    assert manifest["task_ids"] == [t.id for t in tasks]
    assert set((out / "train.jsonl").read_text().splitlines()) <= set(
        frozen_train.read_text().splitlines()
    )
    with pytest.raises(FileExistsError):
        prepare_active5(frozen_train, out)
    frozen_train.write_text(frozen_train.read_text() + "\n")
    with pytest.raises(ValueError, match="hash"):
        prepare_active5(frozen_train, tmp_path / "bad")


def control_report(frozen_train, tmp_path):
    rows = [json.loads(line) for line in frozen_train.read_text().splitlines()][:2]
    path = tmp_path / "dev.jsonl"
    path.write_text("".join(json.dumps({**row, "split": "hard_dev"}) + "\n" for row in rows))
    report = evaluate(path, oracle, {key: "fixed" for key in PROTOCOL_FIELDS})
    report.update(git_revision="same", git_dirty=False)
    return report


def test_control_requires_identical_outputs_not_only_scores(frozen_train, tmp_path):
    before = control_report(frozen_train, tmp_path)
    after = copy.deepcopy(before)
    assert compare_control(before, after)["passed"]
    after["results"][0]["text"] += " More reasoning"
    result = compare_control(before, after)
    assert not result["passed"] and len(result["different_ids"]) == 1


@pytest.mark.parametrize("field", ["dtype", "workers", "gpu", "resolved_revision", "packages"])
def test_control_rejects_missing_or_different_execution_metadata(frozen_train, tmp_path, field):
    before = control_report(frozen_train, tmp_path)
    after = copy.deepcopy(before)
    after["metadata"].pop(field)
    with pytest.raises(ValueError, match=field):
        compare_control(before, after)
    after["metadata"][field] = "different"
    with pytest.raises(ValueError, match=field):
        compare_control(before, after)


def test_pair_reports_retained_and_excluded_gains_without_dropping_regressions():
    archive = (
        Path(__file__).resolve().parents[1] / "results/reward-audit-2026-10-18/artifacts.tar.gz"
    )
    with tarfile.open(archive) as stream:
        reports = [
            json.load(stream.extractfile(f"runs/reward-audit-20261018/{side}/original.json"))
            for side in ("before", "after")
        ]
    for report in reports:
        report["metadata"] = {key: "fixed" for key in PROTOCOL_FIELDS}
        report["metadata"]["max_new_tokens"] = 2048
        report.update(git_revision="same", git_dirty=False)
    training = {
        "sampled_completion_tokens": 363606,
        "budget_complete": False,
        "stop_reason": "max_steps",
        "group_counts": {"mixed": 29},
    }
    summary = summarize_pair(*reports, training)
    assert reports[0]["dataset_sha256"] == DEV_SHA256
    assert summary["slices"]["all"]["gain"] == pytest.approx(1 / 56)
    assert summary["slices"]["retained"]["pairs"] == 40
    assert summary["slices"]["excluded"]["pairs"] == 16
    assert summary["budget_complete"] is False
    assert summary["before_format_valid"] == 38
    assert summary["after_format_valid"] == 31
