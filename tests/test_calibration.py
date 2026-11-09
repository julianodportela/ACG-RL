import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from acg_rl.calibration import (
    compare_conditions,
    partition_tasks,
    probe_prompt,
    rank_screen,
    restore_calibration_inputs,
    validate_probe_rows,
)
from acg_rl.evaluation import oracle
from acg_rl.tasks import TaskConfig, generate

SPEC = importlib.util.spec_from_file_location(
    "calibrate_solver", Path(__file__).resolve().parents[1] / "scripts/calibrate_solver.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def tasks():
    unique = {}
    for seed in range(100):
        task = generate(TaskConfig(length=2, symbols=4, max_clues=6), seed)
        unique[task.id] = task
        if len(unique) == 8:
            return list(unique.values())
    raise AssertionError("Fixture could not generate eight unique puzzles")


def records(tasks, scores, prefix="probe"):
    rows = []
    for i, task in enumerate(tasks):
        rewards = scores[i]
        mean = sum(rewards) / 4
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / 3)
        for sample, score in enumerate(rewards):
            rows.append(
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
    return rows


def condition_rows(tasks, scores, prefix, condition):
    return [{**row, "condition": condition} for row in records(tasks, scores, prefix)]


def test_partitions_are_repeatable_disjoint_and_do_not_pad(tasks):
    parts = partition_tasks(tasks)
    assert parts == partition_tasks(list(reversed(tasks)))
    value = next(iter(parts.values()))
    assert len(value["screen"]) == len(value["confirm"]) == 4
    assert not {t.id for t in value["screen"]} & {t.id for t in value["confirm"]}
    with pytest.raises(ValueError, match="distinct"):
        partition_tasks(tasks[:4])
    with pytest.raises(ValueError, match="multiple"):
        partition_tasks(tasks, 3)
    with pytest.raises(ValueError, match="unique"):
        partition_tasks(tasks + tasks)


@pytest.mark.parametrize("version", ["original", "length-matched-v1"])
def test_prompts_do_not_read_solution_and_control_withholds_clues(tasks, version):
    task = tasks[0]
    changed_answer = replace(task, answer=(99, 99))
    for condition in ("clues", "no_clues"):
        assert probe_prompt(task, condition, version) == probe_prompt(
            changed_answer, condition, version
        )
    assert probe_prompt(task, "clues", version) == task.prompt(version)
    control = probe_prompt(task, "no_clues", version)
    assert "No clues are provided" in control and "unique" not in control
    assert "-> exact=" not in control


def test_saved_rewards_tokens_and_advantages_are_independently_checked(tasks):
    rows = records(tasks[:4], [[1, 0, 1, 0]] * 4)
    validate_probe_rows(rows, tasks[:4], 20)
    for field, wrong in [
        ("reward", 0),
        ("advantage", 0),
        ("advantage", float("nan")),
        ("output_tokens", 99),
        ("task_id", "different"),
        ("format_valid", False),
    ]:
        broken = [dict(r) for r in rows]
        broken[0][field] = wrong
        with pytest.raises(ValueError):
            validate_probe_rows(broken, tasks[:4], 20)


def test_half_solved_half_failed_is_not_a_mixed_reward_signal(tasks):
    task_subset = tasks[:4]
    rows = condition_rows(task_subset, [[1] * 4] * 2 + [[0] * 4] * 2, "a", "clues")
    rows += condition_rows(task_subset, [[0] * 4] * 4, "b", "no_clues")
    comparison = compare_conditions(rows, tasks[0].config)
    assert comparison["conditions"]["clues"]["accuracy"] == 0.5
    assert comparison["conditions"]["clues"]["mixed_group_rate"] == 0
    assert not comparison["has_mixed_rewards"]


def test_no_clue_success_is_reported_without_claiming_reasoning(tasks):
    rows = condition_rows(tasks[:4], [[1, 1, 0, 0]] * 4, "a", "clues")
    rows += condition_rows(tasks[:4], [[1, 1, 0, 0]] * 4, "b", "no_clues")
    compared = compare_conditions(rows, tasks[0].config)
    assert compared["clue_minus_no_clue_accuracy"] == 0
    assert "exploratory_gate_passed" not in compared
    assert rank_screen(rows, [tasks[0].config])[0] == compared


def test_runtime_screen_selects_before_confirmation_and_saves_raw_rows(tasks, tmp_path):
    parts = partition_tasks(tasks)
    calls = []

    def sampler(batch, condition):
        if len(calls) == 2:
            assert (tmp_path / "selection.json").exists()
        prefix = str(len(calls))
        calls.append((batch, condition))
        # All outputs valid, with two right/two wrong; wrong valid answers made below.
        result = records(
            batch, [[1, 1, 0, 0]] * 4 if condition == "clues" else [[0] * 4] * 4, prefix
        )
        for row, task in zip(result, [t for t in batch for _ in range(4)], strict=True):
            if not row["reward"]:
                answer = list(task.answer)
                answer[0] = (answer[0] + 1) % task.config.symbols
                row["text"] = "<answer>" + " ".join(map(str, answer)) + "</answer>"
                row["format_valid"] = True
        return result

    plan = dict(rounds=1, sampling={"max_completion_length": 20})
    summary = runner.run_screen(plan, parts, sampler, tmp_path, max_tokens=1000, max_seconds=10)
    assert summary["status"] == "completed" and summary["confirmation"] is not None
    assert summary["ready_for_training"] is None
    assert summary["optimizer_updates"] == 0
    assert len(calls) == 4
    assert summary["sampled_completion_tokens"] == 128
    saved = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert len(saved) == 64
    assert {r["task_id"] for r in saved if r["stage"] == "screen"}.isdisjoint(
        {r["task_id"] for r in saved if r["stage"] == "confirm"}
    )


def test_budget_stop_never_selects_from_an_incomplete_screen(tasks, tmp_path):
    calls = []

    def sampler(batch, condition):
        calls.append(condition)
        return records(batch, [[0] * 4] * 4, str(len(calls)))

    summary = runner.run_screen(
        dict(rounds=1, sampling={"max_completion_length": 20}),
        partition_tasks(tasks),
        sampler,
        tmp_path,
        max_tokens=1,
        max_seconds=10,
    )
    assert summary["status"] == "incomplete"
    assert summary["stop_reason"] == "sampled_token_limit"
    assert summary["sampled_completion_tokens"] == 32  # Entire batch still charged.
    assert summary["selected_config"] is None and summary["ready_for_training"] is None


def test_failures_preserve_failure_report(tasks, tmp_path):
    def sampler(batch, condition):
        raise RuntimeError("GPU failure")

    with pytest.raises(RuntimeError, match="GPU failure"):
        runner.run_screen(
            dict(rounds=1),
            partition_tasks(tasks),
            sampler,
            tmp_path,
            max_tokens=100,
            max_seconds=10,
        )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["ready_for_training"] is None


def test_no_mixed_groups_stops_without_confirmation(tasks, tmp_path):
    calls = []

    def sampler(batch, condition):
        calls.append(condition)
        return records(batch, [[0] * 4] * 4, str(len(calls)))

    summary = runner.run_screen(
        dict(rounds=1, sampling={"max_completion_length": 20}),
        partition_tasks(tasks),
        sampler,
        tmp_path,
        max_tokens=1000,
        max_seconds=10,
    )
    assert summary["status"] == "completed"
    assert summary["stop_reason"] == "no_mixed_reward_configuration"
    assert summary["selected_config"] is None and summary["confirmation"] is None
    assert len(calls) == 2


def test_rejected_batch_is_preserved_and_its_cost_is_reported(tasks, tmp_path):
    def sampler(batch, condition):
        rows = records(batch, [[0] * 4] * 4)
        rows[0]["advantage"] = 1  # Deliberately corrupt the sampler output.
        return rows

    with pytest.raises(ValueError, match="advantage"):
        runner.run_screen(
            dict(rounds=1, sampling={"max_completion_length": 20}),
            partition_tasks(tasks),
            sampler,
            tmp_path,
            max_tokens=1000,
            max_seconds=10,
        )
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["sampled_completion_tokens"] == 32
    assert len((tmp_path / "samples.jsonl").read_text().splitlines()) == 16


def test_archive_restore_validates_existing_files_before_any_write(tmp_path):
    root = Path(__file__).resolve().parents[1]
    folder = root / "results/calibration-2026-10-18"
    destination = tmp_path / "data"
    destination.mkdir()
    (destination / "test_ood.jsonl").write_text("local changes")
    with pytest.raises(ValueError, match="Refusing"):
        restore_calibration_inputs(
            destination, folder / "artifacts.tar.gz", folder / "inventory.json"
        )
    assert not (destination / "train.jsonl").exists()
    (destination / "test_ood.jsonl").unlink()
    restore_calibration_inputs(destination, folder / "artifacts.tar.gz", folder / "inventory.json")
    assert (destination / "manifest.json").exists()


def test_prepare_only_uses_train_rows_without_loading_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["calibrate_solver.py", "--out", "plan", "--prepare-only"])

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU preparation must not load model dependencies")

    monkeypatch.setattr(runner, "build_trainer", forbidden)
    runner.main()
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert plan["maximum_planned_completions"] == 256
    assert plan["optimizer_updates"] == 0 and not plan["final_tests_scored"]
    from acg_rl.data import read_tasks

    _, train = read_tasks(tmp_path / "data/calibration-v1/train.jsonl")
    train_ids = {t.id for t in train}
    for stages in plan["partitions"].values():
        assert {row["id"] for stage in stages.values() for row in stage} <= train_ids
