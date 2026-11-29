import importlib.util
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from acg_rl.calibration import make_probe_sampler, restore_calibration_inputs
from acg_rl.calibration import probe_prompt as original_probe_prompt
from acg_rl.curriculum import Benchmarks
from acg_rl.evaluation import oracle
from acg_rl.focused_calibration import FOCUS, structure_id
from acg_rl.tasks import Clue, Task, TaskConfig
from acg_rl.viability import (
    PROMPTS,
    load_matrix,
    matrix_prompt,
    matrix_summary,
    prepare_matrix,
    summarize_arm,
    uniform_guess_rate,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "viability_runner", ROOT / "scripts/run_viability_matrix.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def matrix():
    return load_matrix(ROOT / "configs/viability-matrix-v1.json")


@pytest.fixture
def benchmarks(tmp_path):
    source = ROOT / "results/calibration-2026-10-18"
    destination = tmp_path / "benchmark"
    restore_calibration_inputs(destination, source / "artifacts.tar.gz", source / "inventory.json")
    return Benchmarks.load(destination)


def fake_rows(tasks, condition, call):
    rows = []
    for index, task in enumerate(tasks):
        scores = (1, 0, 0, 0) if condition == "clues" else (0, 0, 0, 0)
        mean = sum(scores) / 4
        std = math.sqrt(sum((s - mean) ** 2 for s in scores) / 3)
        for sample, score in enumerate(scores):
            rows.append(
                dict(
                    group_id=f"{call}:{index}",
                    sample_index=sample,
                    task_id=task.id,
                    config_key=task.config.key,
                    text=oracle(task).text if score else "No answer",
                    reward=score,
                    format_valid=bool(score),
                    input_tokens=20,
                    output_tokens=2,
                    completion_ids=[1, 2],
                    token_limit_hit=False,
                    eos_observed=True,
                    advantage=(score - mean) / (std + 1e-4),
                    condition=condition,
                )
            )
    return rows


@pytest.mark.parametrize("stage,completions", [(1, 640), (2, 384)])
def test_frozen_ids_budgets_and_exclusions(matrix, benchmarks, stage, completions):
    tasks, plan = prepare_matrix(matrix, benchmarks, stage)
    assert [t.id for t in tasks] == matrix["data"]["screening_task_ids"]
    assert len(tasks) == len({t.id for t in tasks}) == 16
    assert not {t.id for t in tasks} & benchmarks.excluded_ids
    assert plan["budget"]["maximum_completions"] == completions
    assert plan["optimizer_updates"] == 0 and not plan["final_tests_scored"]
    matrix["data"]["screening_task_ids"][0] = "different"
    with pytest.raises(ValueError, match="frozen"):
        prepare_matrix(matrix, benchmarks, stage)


def test_prompt_interventions_are_controlled_and_never_read_answer(matrix, benchmarks):
    task = prepare_matrix(matrix, benchmarks, 1)[0][0]
    for version in PROMPTS:
        for condition in ("clues", "no_clues"):
            assert matrix_prompt(task, condition, version) == matrix_prompt(
                replace(task, answer=(99, 99)), condition, version
            )
        blind = matrix_prompt(task, "no_clues", version)
        assert "-> exact=" not in blind and "unique" not in blind
        assert "No clues are provided" in blind
    assert matrix_prompt(task, "clues", "original") == task.prompt()
    a1 = matrix_prompt(task, "clues", "length-matched-v1")
    assert a1.rsplit("\n", 1)[0] == task.prompt().rsplit("\n", 1)[0]
    assert (
        matrix_prompt(task, "no_clues", "length-matched-v1").rsplit("\n", 1)[0]
        == (original_probe_prompt(task, "no_clues").rsplit("\n", 1)[0])
    )
    assert "<answer>x y</answer>" in a1
    a2 = matrix_prompt(task, "clues", "explicit-rules-v1")
    assert "smaller of its count" in a2 and "Feedback examples" not in a2
    a3 = matrix_prompt(task, "clues", "worked-feedback-v1")
    assert "If the secret were A A" in a3
    assert a3.index("Feedback examples") < a3.index("Now solve") < a3.index("-> exact=")


def test_prompt_builder_generalizes_across_configs():
    task = Task(
        TaskConfig(length=3, symbols=4, repeats=False, max_clues=6, overlap=0.0),
        (Clue((0, 1, 2), 1, 1),),
        (1, 0, 2),
    )
    prompt = matrix_prompt(task, "clues", "worked-feedback-v1")
    assert "length 3" in prompt and "integers 0 through 3" in prompt
    assert "Repeated symbols are not allowed" in prompt
    assert "exactly three integers" in prompt and "<answer>x y z</answer>" in prompt
    assert "Replace x, y and z" in prompt
    assert "If the secret were A A" in prompt
    blind = matrix_prompt(task, "no_clues", "worked-feedback-v1")
    assert "-> exact=" not in blind and "No clues are provided" in blind
    # The frozen focused cell keeps its exact historical wording.
    focused = Task(FOCUS, (Clue((0, 2), 0, 2),), (2, 0))
    legacy = matrix_prompt(focused, "clues", "worked-feedback-v1")
    assert "exactly two integers" in legacy and "<answer>x y</answer>" in legacy
    assert "Repeated symbols are allowed in this puzzle." in legacy


def test_structure_and_guess_rate_follow_the_task_config():
    task = Task(
        TaskConfig(length=3, symbols=4, repeats=False, max_clues=6, overlap=0.0),
        (Clue((0, 1, 2), 1, 1),),
        (1, 0, 2),
    )
    assert structure_id(task) == structure_id(task)
    assert structure_id(task) != structure_id(Task(FOCUS, task.clues, (2, 0)))
    assert uniform_guess_rate(task.config.key) == 1 / 24
    assert uniform_guess_rate(FOCUS.key) == 1 / 9


def test_matrix_is_not_accidentally_confounded(matrix):
    arms = {a["id"]: a for a in matrix["arms"]}
    for left, right, changed in [
        ("A0", "A1", "prompt"),
        ("A1", "A2", "prompt"),
        ("A2", "A3", "prompt"),
        ("A5", "A6", "max_completion_length"),
        ("A6", "A7", "enable_thinking"),
    ]:
        differences = {k for k in arms[left] if arms[left][k] != arms[right][k]}
        assert differences - {"id", "change", "compare_to", "stage"} == {changed}


def test_complete_arm_and_partial_budget_preserve_cost(matrix, benchmarks, tmp_path):
    tasks, plan = prepare_matrix(matrix, benchmarks, 1)
    calls = []

    def sampler(batch, condition):
        calls.append(condition)
        return fake_rows(batch, condition, len(calls))

    complete = runner.run_arm(
        tasks, plan["arms"][0], sampler, tmp_path, max_seconds=10, max_tokens=1000
    )
    assert complete["status"] == "completed" and complete["complete"]
    assert complete["completions"] == 128 and complete["sampled_completion_tokens"] == 256
    assert complete["conditions"]["clues"]["mixed_groups"] == 16
    assert complete["clue_minus_no_clue_accuracy"] == 0.25
    assert len(complete["per_puzzle"]) == 16
    other = tmp_path / "partial"
    other.mkdir()
    partial = runner.run_arm(tasks, plan["arms"][0], sampler, other, max_seconds=10, max_tokens=1)
    assert partial["status"] == "incomplete" and not partial["complete"]
    assert partial["sampled_completion_tokens"] == 32
    assert partial["budget_overshoot_tokens"] == 31


def test_bad_advantages_stop_and_preserve_raw_outputs(matrix, benchmarks, tmp_path):
    tasks, plan = prepare_matrix(matrix, benchmarks, 1)

    def sampler(batch, condition):
        rows = fake_rows(batch, condition, 1)
        rows[0]["advantage"] = float("nan")
        return rows

    with pytest.raises(ValueError, match="advantage"):
        runner.run_arm(tasks, plan["arms"][0], sampler, tmp_path, max_seconds=10, max_tokens=1000)
    assert len((tmp_path / "samples.jsonl").read_text().splitlines()) == 16
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["sampled_completion_tokens"] == 32


def test_sampler_really_renders_thinking_mode_and_new_prompt(matrix, benchmarks, tmp_path):
    tasks = prepare_matrix(matrix, benchmarks, 2)[0][:4]
    seen = []

    def generate(inputs):
        seen.extend(inputs)
        (tmp_path / "rollouts.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in fake_rows(tasks, "clues", 1))
        )

    def template(messages, **kwargs):
        assert kwargs["enable_thinking"] is True
        return messages[0]["content"] + "\n<think>"

    sampler = make_probe_sampler(
        SimpleNamespace(_generate_and_score_completions=generate),
        SimpleNamespace(apply_chat_template=template),
        tmp_path,
        prompt_builder=lambda t, c: matrix_prompt(t, c, "worked-feedback-v1"),
        enable_thinking=True,
    )
    assert len(sampler(tasks, "clues")) == 16
    assert all("Feedback examples" in r["prompt"] and r["prompt"].endswith("<think>") for r in seen)


def test_paired_comparisons_only_use_completed_arms(matrix, benchmarks):
    tasks, plan = prepare_matrix(matrix, benchmarks, 1)
    rows = fake_rows(tasks, "clues", 1) + fake_rows(tasks, "no_clues", 2)
    first = summarize_arm(rows, tasks)
    summary = matrix_summary(plan, {"A0": first, "A1": first})
    assert summary["comparisons"]["A1"]["mean_accuracy_difference"] == 0
    summary = matrix_summary(plan, {"A0": first, "A1": {**first, "complete": False}})
    assert summary["comparisons"] == {}
    summary = matrix_summary(plan, {"A0": first, "A1": {**first, "status": "failed"}})
    assert summary["comparisons"] == {}
    with pytest.raises(ValueError, match="complete group"):
        summarize_arm(rows + rows[:4], tasks)


def test_cpu_preparation_never_imports_model_or_launches_children(tmp_path, monkeypatch):
    out = tmp_path / "plan"
    monkeypatch.setattr("sys.argv", ["matrix", "--prepare-only", "--out", str(out)])

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU planning must not build a trainer or launch children")

    monkeypatch.setattr(runner, "build_trainer", forbidden)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "fake-git-state")
    monkeypatch.setattr(runner.subprocess, "run", forbidden)
    runner.main()
    plan = json.loads((out / "plan.json").read_text())
    assert len(plan["tasks"]) == 16 and len(plan["arms"]) == 5
    assert (out / "tasks.jsonl").is_file()


@pytest.mark.parametrize("failure", [False, True, "timeout"])
def test_parent_orchestration_and_failed_journal_cost(tmp_path, monkeypatch, failure):
    out = tmp_path / "matrix"
    monkeypatch.setattr("sys.argv", ["matrix", "--out", str(out)])
    calls = []

    def child(command, **kwargs):
        arm_out = Path(command[command.index("--out") + 1])
        calls.append(command[command.index("--internal-arm") + 1])
        plan = json.loads((out / "plan.json").read_text())
        from acg_rl.tasks import Task

        tasks = [Task.from_dict(t) for t in plan["tasks"]]
        if failure:
            (arm_out / "rollouts.jsonl").write_text('{"output_tokens":17}\n{"unfinished":')
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, 1)
            return SimpleNamespace(returncode=1)
        rows = fake_rows(tasks, "clues", 1) + fake_rows(tasks, "no_clues", 2)
        runner.save_json(
            arm_out / "summary.json", dict(summarize_arm(rows, tasks), status="completed")
        )
        runner.save_json(arm_out / "run_config.json", {"gpu": "fake"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "fake-git-state")
    monkeypatch.setattr(runner.subprocess, "run", child)
    if failure:
        with pytest.raises(SystemExit) as error:
            runner.main()
        assert error.value.code == 2
    else:
        runner.main()
    summary = json.loads((out / "summary.json").read_text())
    assert calls == (["A0"] if failure else [f"A{i}" for i in range(5)])
    assert summary["sampled_completion_tokens"] == (17 if failure else 1280)
    assert summary["status"] == ("failed" if failure else "completed")
    assert (out / "report.md").is_file()


def test_stage_two_reuses_reference_and_computes_cross_stage_comparisons(tmp_path, monkeypatch):
    def child(command, **kwargs):
        arm_out = Path(command[command.index("--out") + 1])
        plan = json.loads((arm_out.parent / "plan.json").read_text())
        from acg_rl.tasks import Task

        tasks = [Task.from_dict(t) for t in plan["tasks"]]
        rows = fake_rows(tasks, "clues", 1) + fake_rows(tasks, "no_clues", 2)
        runner.save_json(
            arm_out / "summary.json", dict(summarize_arm(rows, tasks), status="completed")
        )
        runner.save_json(arm_out / "run_config.json", {"gpu": "fake"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "fake-git-state")
    monkeypatch.setattr(runner.subprocess, "run", child)
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setattr("sys.argv", ["matrix", "--out", str(first)])
    runner.main()
    monkeypatch.setattr(
        "sys.argv", ["matrix", "--stage", "2", "--reference", str(first), "--out", str(second)]
    )
    runner.main()
    summary = json.loads((second / "summary.json").read_text())
    assert summary["status"] == "completed" and len(summary["arms"]) == 8
    assert summary["comparisons"]["A5"]["control"] == "A3"
    assert summary["comparisons"]["A7"]["control"] == "A6"
    assert summary["completions"] == 1024
    assert summary["stage_sampled_completion_tokens"] == 768
    # Source changes invalidate cross-stage pooling even when the matrix file is identical.
    plan = json.loads((first / "plan.json").read_text())
    plan["source_sha256"] = {}
    runner.save_json(first / "plan.json", plan)
    monkeypatch.setattr(
        "sys.argv",
        [
            "matrix",
            "--stage",
            "2",
            "--reference",
            str(first),
            "--out",
            str(tmp_path / "bad-source"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2


@pytest.mark.parametrize("truncate", [False, True])
def test_execute_thinking_arm_audits_mode_weights_and_lengths(
    matrix, benchmarks, tmp_path, monkeypatch, truncate
):
    tasks, plan = prepare_matrix(matrix, benchmarks, 2)
    arm = plan["arms"][-1]
    out = tmp_path / "A7"
    out.mkdir()
    calls = []

    class FakeParameter:
        requires_grad = True

        def detach(self):
            return self

        contiguous = detach
        cpu = detach
        numpy = detach

        def view(self, dtype):
            return self

        def tobytes(self):
            return b"unchanged weights"

    class FakeTokenizer:
        unk_token_id = -1

        def apply_chat_template(self, messages, **settings):
            assert settings["enable_thinking"] is True
            return messages[0]["content"] + "\n<think>"

        def __call__(self, prompt, **kwargs):
            return {"input_ids": [1] * (1025 if truncate else 200)}

        def convert_tokens_to_ids(self, token):
            assert token == "</think>"
            return 2

    def generate(inputs):
        assert all("<think>" in row["prompt"] for row in inputs)
        condition = "no_clues" if "No clues are provided" in inputs[0]["prompt"] else "clues"
        by_id = {t.id: t for t in tasks}
        batch = [by_id[inputs[i]["task_id"]] for i in range(0, len(inputs), 4)]
        calls.append(condition)
        with (out / "rollouts.jsonl").open("a") as stream:
            for row in fake_rows(batch, condition, len(calls)):
                stream.write(json.dumps(row) + "\n")

    trainer = SimpleNamespace(
        model=SimpleNamespace(
            named_parameters=lambda: [("lora_A", FakeParameter())], train=lambda: None
        ),
        args=SimpleNamespace(max_prompt_length=1024),
        state=SimpleNamespace(global_step=0),
        token_budget=SimpleNamespace(optimizer_steps=0),
        _generate_and_score_completions=generate,
    )

    def build(args, tasks):
        runner.save_json(out / "run_config.json", dict(resolved_revision=plan["model"]["revision"]))
        return trainer, FakeTokenizer()

    monkeypatch.setattr(runner, "build_trainer", build)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            uint8="byte",
            cuda=SimpleNamespace(
                max_memory_allocated=lambda: 100,
                max_memory_reserved=lambda: 200,
                reset_peak_memory_stats=lambda: None,
            ),
        ),
    )
    if truncate:
        with pytest.raises(RuntimeError, match="truncated"):
            runner.execute_arm(plan, arm, out, 10, 1000, None)
        assert calls == []
        return
    summary = runner.execute_arm(plan, arm, out, 10, 1000, None)
    assert summary["status"] == "completed" and len(calls) == 8
    assert summary["conditions"]["clues"]["thinking_closed"] == 64
    assert summary["conditions"]["clues"]["reasoning_tokens"] == 64
    metadata = json.loads((out / "run_config.json").read_text())
    assert metadata["initial_adapter_sha256"] == metadata["final_adapter_sha256"]
    assert metadata["enable_thinking"] is True
    assert (out / "memory_profile.json").is_file()


def test_stage_two_requires_completed_reference(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["matrix", "--stage", "2", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
