"""Offline cap rescoring and paired deltas over saved evaluation samples."""

import json
from dataclasses import asdict

import pytest

from acg_rl.evaluation import paired_bootstrap, paired_delta
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.pilot_runtime import cap_task_scores
from acg_rl.protocol import SolverProtocol
from acg_rl.tasks import TaskConfig


class FakeTokenizer:
    table = {1: "<think>x</think>", 2: "<answer>0 1</answer>"}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.table[i] for i in ids)


def write_eval(directory, rows, protocol=None):
    directory.mkdir()
    protocol = protocol or LearningProtocol(version="curriculum-v1")
    (directory / "report.json").write_text(
        json.dumps({"status": "completed", "protocol": asdict(protocol)})
    )
    (directory / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def row(task_id, ids, reward):
    return dict(
        task_id=task_id,
        config_key=TaskConfig(length=2, symbols=3, repeats=False).key,
        answer=[0, 1],
        completion_ids=ids,
        reward=reward,
    )


def test_cap_rescoring_separates_finished_answers_from_capped_ones(tmp_path):
    directory = tmp_path / "eval"
    write_eval(directory, [row("t1", [1, 2], 1), row("t2", [1], 0)])
    scores = cap_task_scores(directory, FakeTokenizer(), [1, 2])
    assert scores[1]["t1"] == 0  # the answer tag is cut off at cap 1
    assert scores[1]["t2"] == 0
    assert scores[2]["t1"] == 1
    assert scores[2]["t2"] == 0
    assert scores[None]["t1"] == 1  # stored full-cap reward passes through


def test_cap_rescoring_rejects_incomplete_evaluations(tmp_path):
    directory = tmp_path / "eval"
    write_eval(directory, [row("t1", [1, 2], 1)])
    report = json.loads((directory / "report.json").read_text())
    report.update(status="incomplete", stop_reason="walltime_limit")
    (directory / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="incomplete"):
        cap_task_scores(directory, FakeTokenizer(), [1])


def test_cap_rescoring_rebuilds_solver_pilot_v2_protocols(tmp_path):
    directory = tmp_path / "eval"
    write_eval(directory, [row("t1", [1, 2], 1)], protocol=SolverProtocol())
    scores = cap_task_scores(directory, FakeTokenizer(), [1, 2])
    assert scores[1]["t1"] == 0
    assert scores[2]["t1"] == 1


def test_paired_bootstrap_scales_indices_with_resamples():
    deltas = [0.0, 0.5, 1.0]
    lo, hi = paired_bootstrap(deltas, resamples=100)
    assert 0.0 <= lo <= hi <= 1.0
    with pytest.raises(ValueError, match="resample"):
        paired_bootstrap(deltas, resamples=0)


def test_paired_delta_needs_identical_ids_and_returns_interval():
    out = paired_delta({"a": 0.5, "b": 0.25}, {"a": 0.75, "b": 0.75})
    assert out["delta"] == pytest.approx(0.375)
    assert out["pairs"] == 2
    lo, hi = out["delta_ci95_bootstrap"]
    assert lo <= out["delta"] <= hi
    with pytest.raises(ValueError, match="identical"):
        paired_delta({"a": 0.5}, {"a": 0.5, "b": 0.5})
