import importlib.util
import json
import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from acg_rl.calibration import make_probe_sampler, restore_calibration_inputs
from acg_rl.curriculum import Benchmarks
from acg_rl.evaluation import oracle
from acg_rl.focused_calibration import (
    FOCUS,
    clue_features,
    describe_cohorts,
    prepare_cohorts,
    structure_id,
    summarize_focus,
)
from acg_rl.tasks import Clue, Task

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "calibrate_focused", ROOT / "scripts/calibrate_focused.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def benchmarks(tmp_path):
    folder = ROOT / "results/calibration-2026-10-18"
    destination = tmp_path / "benchmarks"
    restore_calibration_inputs(destination, folder / "artifacts.tar.gz", folder / "inventory.json")
    return Benchmarks.load(destination)


def fake_rows(tasks, condition, prefix):
    result = []
    for i, task in enumerate(tasks):
        scores = [1, 1, 0, 0] if condition == "clues" else [0, 0, 0, 0]
        mean = sum(scores) / 4
        std = math.sqrt(sum((r - mean) ** 2 for r in scores) / 3)
        for sample, score in enumerate(scores):
            result.append(
                dict(
                    group_id=f"{prefix}:{i}",
                    sample_index=sample,
                    task_id=task.id,
                    config_key=task.config.key,
                    text=oracle(task).text if score else "No answer",
                    reward=score,
                    format_valid=bool(score),
                    input_tokens=10,
                    output_tokens=2,
                    completion_ids=[1, 2],
                    token_limit_hit=False,
                    advantage=(score - mean) / (std + 1e-4),
                )
            )
    return result


def test_frozen_replay_and_fresh_generation_exclude_all_benchmark_ids(benchmarks):
    cohorts = prepare_cohorts(benchmarks)
    assert cohorts == prepare_cohorts(benchmarks)
    assert len(cohorts["replay"]) == 8 and len(cohorts["fresh"]) == 16
    assert {t.id for t in cohorts["replay"]} <= {t.id for t in benchmarks.training_tasks}
    assert not {t.id for t in cohorts["fresh"]} & benchmarks.excluded_ids
    assert len({t.id for tasks in cohorts.values() for t in tasks}) == 24
    assert all(t.config == FOCUS for tasks in cohorts.values() for t in tasks)
    with pytest.raises(ValueError, match="multiple"):
        prepare_cohorts(benchmarks, 3)


def test_focused_replay_rejects_a_changed_benchmark(benchmarks):
    with pytest.raises(ValueError, match="unchanged"):
        prepare_cohorts(replace(benchmarks, manifest_sha256="different"))


def test_clue_pattern_is_defined_by_inputs_and_not_model_answers():
    simple = Task(FOCUS, (Clue((0, 0), 0, 0), Clue((1, 1), 0, 0)), (2, 2))
    other = Task(FOCUS, (Clue((2, 2), 1, 0), Clue((0, 2), 0, 1)), (2, 1))
    assert clue_features(simple)["pattern"] == "zero_feedback_suffices"
    assert clue_features(other)["pattern"] == "other_feedback_needed"
    assert clue_features(simple) == clue_features(replace(simple, answer=(99, 99)))


def test_structure_identity_recognizes_symbol_and_position_renaming():
    task = Task(FOCUS, (Clue((2, 2), 1, 0), Clue((0, 2), 0, 1)), (2, 1))

    def remap(code):
        return tuple((symbol + 1) % 3 for symbol in reversed(code))

    variant = Task(
        FOCUS,
        tuple(Clue(remap(c.guess), c.exact, c.misplaced) for c in task.clues),
        remap(task.answer),
    )
    assert structure_id(task) == structure_id(variant)


def test_descriptions_report_symmetry_without_claiming_new_structures(benchmarks):
    cohorts = prepare_cohorts(benchmarks)
    descriptions = describe_cohorts(cohorts)
    assert len(descriptions["tasks"]) == 24
    assert descriptions["unique_structures"]["fresh"] <= 16
    assert 0 <= descriptions["fresh_puzzles_structurally_equivalent_to_replay"] <= 16


def test_repetitions_preserve_four_sample_groups_and_separate_cohorts(benchmarks, tmp_path):
    all_cohorts = prepare_cohorts(benchmarks)
    cohorts = {name: tasks[:4] for name, tasks in all_cohorts.items()}
    calls = []

    def sampler(batch, condition):
        calls.append(condition)
        return fake_rows(batch, condition, str(len(calls)))

    summary = runner.run_focus(
        cohorts, sampler, tmp_path, rounds=2, completion_cap=20, max_tokens=1000, max_seconds=10
    )
    assert summary["status"] == "completed" and summary["complete"]
    assert summary["completions"] == 128 and len(calls) == 8
    assert summary["sampled_completion_tokens"] == 256
    assert summary["optimizer_updates"] == 0 and summary["ready_for_training"] is None
    for item in summary["per_puzzle"]:
        assert item["conditions"]["clues"]["completions"] == 8
        assert item["conditions"]["clues"]["mixed_groups"] == 2
        assert item["conditions"]["clues"]["accuracy"] == 0.5
    assert (tmp_path / "report.md").is_file()
    assert len((tmp_path / "samples.jsonl").read_text().splitlines()) == 128


def test_token_stop_keeps_complete_generated_batch_and_incomplete_status(benchmarks, tmp_path):
    cohorts = prepare_cohorts(benchmarks)
    calls = []

    def sampler(batch, condition):
        calls.append(condition)
        return fake_rows(batch, condition, str(len(calls)))

    summary = runner.run_focus(cohorts, sampler, tmp_path, max_tokens=1, max_seconds=10)
    assert summary["status"] == "incomplete" and not summary["complete"]
    assert summary["sampled_completion_tokens"] == 32
    assert summary["budget_overshoot_tokens"] == 31
    assert summary["stop_reason"] == "sampled_token_limit"
    assert len(calls) == 1


def test_invalid_generated_rewards_fail_and_preserve_raw_cost(benchmarks, tmp_path):
    def sampler(batch, condition):
        rows = fake_rows(batch, condition, "bad")
        rows[0]["advantage"] = float("nan")
        return rows

    with pytest.raises(ValueError, match="advantage"):
        runner.run_focus(prepare_cohorts(benchmarks), sampler, tmp_path, max_seconds=10)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["sampled_completion_tokens"] == 32


def test_analysis_rejects_duplicate_rounds_and_unknown_tasks(benchmarks):
    cohorts = prepare_cohorts(benchmarks)
    rows = [
        {**r, "cohort": "replay", "condition": "clues", "round": 0}
        for r in fake_rows(cohorts["replay"][:4], "clues", "x")
    ]
    with pytest.raises(ValueError, match="four-sample"):
        summarize_focus(rows + rows, cohorts, 4)
    with pytest.raises(ValueError, match="Unknown"):
        summarize_focus([{**r, "task_id": "not-reserved"} for r in rows], cohorts, 4)


def test_shared_sampler_keeps_prompt_protocol_and_reads_only_new_records(benchmarks, tmp_path):
    tasks = prepare_cohorts(benchmarks)["replay"][:4]
    inputs_seen = []

    def generate(inputs):
        inputs_seen.append(inputs)
        with (tmp_path / "rollouts.jsonl").open("a") as stream:
            for row in fake_rows(tasks, "clues", str(len(inputs_seen))):
                stream.write(json.dumps(row) + "\n")

    def template(messages, **settings):
        assert settings == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return messages[0]["content"]

    trainer = SimpleNamespace(_generate_and_score_completions=generate)
    tokenizer = SimpleNamespace(apply_chat_template=template)
    sampler = make_probe_sampler(trainer, tokenizer, tmp_path)
    assert len(sampler(tasks, "clues")) == len(sampler(tasks, "no_clues")) == 16
    assert len(inputs_seen[0]) == len(inputs_seen[1]) == 16
    assert inputs_seen[0][0]["prompt"] == tasks[0].prompt()
    assert "No clues are provided" in inputs_seen[1][0]["prompt"]
    assert len((tmp_path / "rollouts.jsonl").read_text().splitlines()) == 32


def test_cpu_preparation_freezes_768_samples_without_loading_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["calibrate_focused.py", "--out", "plan", "--prepare-only"])

    def forbidden(*args, **kwargs):
        raise AssertionError("Preparation must not load a model")

    monkeypatch.setattr(runner, "build_trainer", forbidden)
    runner.main()
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert plan["maximum_planned_completions"] == 768
    assert len(plan["cohorts"]["replay"]) == 8 and len(plan["cohorts"]["fresh"]) == 16
    assert plan["prompt_version"] == "original"
    assert plan["sampling"]["num_generations"] == 4
    assert not plan["final_tests_scored"] and plan["optimizer_updates"] == 0


def test_cluster_setup_clears_pythonpath_before_environment_commands(tmp_path):
    scratch = tmp_path / "scratch"
    # Fake setup tools avoid downloads/model imports while checking the inherited environment.
    for path in (scratch / "bootstrap/bin/uv", scratch / "venv/bin/python"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/bash\nif [[ -n "${PYTHONPATH+x}" ]]; then exit 19; fi\nexit 0\n')
        path.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; test -z "${PYTHONPATH+x}"',
            "setup-test",
            str(ROOT / "scripts/bouchet_setup.sh"),
        ],
        env={
            **os.environ,
            "ACG_SCRATCH": str(scratch),
            "ACG_PYTHON": "/fake/python",
            "PYTHONPATH": "/inherited/packages",
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
