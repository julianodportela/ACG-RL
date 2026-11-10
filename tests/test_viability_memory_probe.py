import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "probe_viability_memory", ROOT / "scripts/probe_viability_memory.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize("failure", [False, True, "timeout"])
def test_probe_bounds_one_original_batch_and_retains_failures(tmp_path, monkeypatch, failure):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "plan.json").write_text("{}")
    out = tmp_path / "probe"
    monkeypatch.setattr("sys.argv", ["probe", "--out", str(out), "--reference", str(reference)])
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:10")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:native")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert os.environ["PYTORCH_ALLOC_CONF"] == probe.ALLOCATOR
        assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
        if "--prepare-only" in command:
            assert command[command.index("--stage") + 1] == "2"
            out.mkdir()
            return SimpleNamespace(returncode=0)
        assert "--internal-probe" in command and kwargs["timeout"] == 900
        if failure:
            kwargs["stdout"].write("memory allocation failed with OOM\n")
            kwargs["stdout"].flush()
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, 900)
            return SimpleNamespace(returncode=1)
        probe.save(out / "A6/summary.json", {"stop_reason": "sampled_token_limit"})
        (out / "A6/samples.jsonl").write_text(
            "".join(
                json.dumps(dict(condition="clues", output_tokens=8192, token_limit_hit=True)) + "\n"
                for _ in range(16)
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(probe.subprocess, "run", run)
    if failure:
        with pytest.raises(SystemExit) as error:
            probe.main()
        assert error.value.code == 2
    else:
        probe.main()
    result = json.loads((out / "memory_probe_result.json").read_text())
    assert result["status"] == ("failed_or_timed_out" if failure else "completed_one_batch")
    assert result["allocation_warning_in_log"] == bool(failure)
    assert result["recorded_completions"] == (0 if failure else 16)
    assert len(commands) == 2  # No automatic A7, matrix restart, or training.
    assert result["optimizer_updates"] == 0


def test_probe_preparation_does_not_launch_gpu_child(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:native")
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "plan.json").write_text("{}")
    out = tmp_path / "probe"
    monkeypatch.setattr(
        "sys.argv", ["probe", "--out", str(out), "--reference", str(reference), "--prepare-only"]
    )
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert "--prepare-only" in command
        out.mkdir()

    monkeypatch.setattr(probe.subprocess, "run", run)
    probe.main()
    assert len(calls) == 1
    config = json.loads((out / "memory_probe_config.json").read_text())
    assert config["status"] == "prepared" and not config["shape_or_sampling_changes"]


def test_partial_or_unvalidated_batch_is_not_a_success(tmp_path):
    (tmp_path / "A6").mkdir()
    (tmp_path / "A6/process.log").write_text("")
    probe.save(tmp_path / "A6/summary.json", {"stop_reason": "sampled_token_limit"})
    (tmp_path / "A6/samples.jsonl").write_text(
        '{"condition":"clues","output_tokens":12,"token_limit_hit":false}\n{"partial":'
    )
    result = probe.probe_result(tmp_path, 124, 900)
    assert result["status"] == "failed_or_timed_out" and result["recorded_completion_tokens"] == 12


def test_instrumentation_keeps_execute_arm_protocol(tmp_path, monkeypatch):
    reference, out = tmp_path / "ref", tmp_path / "plan/A6"
    (reference / "A0").mkdir(parents=True)
    out.mkdir(parents=True)
    probe.save(reference / "A0/run_config.json", {"gpu": "NVIDIA L40S"})
    arm = {"id": "A6", "max_completion_length": 8192}
    plan = {"arms": [arm], "tasks": list(range(16))}
    probe.save(out.parent / "plan.json", plan)
    calls = []

    def run_arm(tasks, a, sampler, arm_out, **kwargs):
        assert tasks == list(range(16)) and a == arm and kwargs["max_tokens"] == 1
        assert sampler(tasks[:4], "clues") == "original sampler result"

    def execute(p, a, folder, seconds, tokens, metadata):
        assert p == plan and a == arm and folder == out
        assert seconds == 900 and tokens == 1 and metadata["gpu"] == "NVIDIA L40S"
        fake_runner.run_arm(
            p["tasks"], a, lambda *args: "original sampler result", out, max_tokens=1
        )
        calls.append("execute")

    fake_runner = SimpleNamespace(run_arm=run_arm, execute_arm=execute)
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            memory_stats=lambda: {},
            mem_get_info=lambda: (30, 48),
            memory_allocated=lambda: 10,
            memory_reserved=lambda: 18,
            max_memory_allocated=lambda: 20,
            max_memory_reserved=lambda: 47,
            memory=SimpleNamespace(get_allocator_backend=lambda: "native"),
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    monkeypatch.setitem(__import__("sys").modules, "run_viability_matrix", fake_runner)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", probe.ALLOCATOR)
    probe.child_probe(out, reference, 900)
    snapshots = [
        json.loads(line) for line in (out / "allocator_snapshots.jsonl").read_text().splitlines()
    ]
    assert [s["phase"] for s in snapshots] == [
        "before_generation_and_scoring",
        "after_generation_and_scoring",
    ]
    assert calls == ["execute"]
