"""Allocation reuse and resident-model behavior without Slurm or model imports."""

import importlib.util
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

SPEC = importlib.util.spec_from_file_location(
    "bouchet_session", Path(__file__).resolve().parents[1] / "scripts/evaluate_bouchet.py"
)
session = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(session)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "ROOT", tmp_path)
    monkeypatch.setattr(session, "STATE", tmp_path / "state")
    data = tmp_path / "data.jsonl"
    data.write_text("{}\n")
    return data


def remember(job_id="123", name=None):
    session.write_json(
        session.STATE / "active.json",
        {"job_id": job_id, "job_name": name or session.JOB_NAME},
    )


def test_concurrent_submissions_share_one_allocation(workspace):
    commands = []
    submitted = False

    def slurm(command, **kwargs):
        nonlocal submitted
        commands.append(command)
        if command[0] == "sbatch":
            submitted = True
            return "123\n"
        if submitted:
            return f"123|PENDING|{session.JOB_NAME}|{session.ROOT}\n"
        return ""

    with patch.object(session.subprocess, "check_output", side_effect=slurm):
        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = list(
                pool.map(lambda i: session.enqueue(workspace, session.ROOT / f"{i}.json"), range(2))
            )
    assert sum(command[0] == "sbatch" for command in commands) == 1
    assert {json.loads(path.read_text())["job_id"] for path in paths} == {"123"}
    assert all(json.loads(path.read_text())["max_new_tokens"] == 2048 for path in paths)


def test_adopted_running_baseline_is_reused(workspace):
    remember(name="acg-qwen17-baseline-2048")
    with patch.object(
        session.subprocess,
        "check_output",
        return_value=(f"123|RUNNING|acg-qwen17-baseline-2048|{session.ROOT}\n"),
    ) as slurm:
        first = session.enqueue(workspace, session.ROOT / "first.json")
        second = session.enqueue(workspace, session.ROOT / "second.json")
    assert first.parent == second.parent == session.STATE / "123"
    assert all(call.args[0][0] == "squeue" for call in slurm.call_args_list)


def test_missing_record_recovers_an_accepted_submission_without_duplicate(workspace):
    with patch.object(
        session.subprocess,
        "check_output",
        return_value=f"123|PENDING|{session.JOB_NAME}|{session.ROOT}\n",
    ) as slurm:
        request = session.enqueue(workspace, session.ROOT / "recovered.json")
    assert json.loads(request.read_text())["job_id"] == "123"
    assert slurm.call_count == 1
    assert slurm.call_args.args[0][0] == "squeue"


def test_expired_session_is_replaced_but_unknown_scheduler_errors_are_not(workspace):
    remember()
    with patch.object(session.subprocess, "check_output", side_effect=["", "124\n"]):
        path = session.enqueue(workspace, session.ROOT / "new.json")
    assert json.loads(path.read_text())["job_id"] == "124"
    with patch.object(
        session.subprocess, "check_output", side_effect=subprocess.CalledProcessError(1, "squeue")
    ) as slurm:
        with pytest.raises(subprocess.CalledProcessError):
            session.enqueue(workspace, session.ROOT / "uncertain.json")
    assert slurm.call_count == 1


def test_ownership_mismatch_and_duplicate_outputs_are_rejected(workspace):
    remember()
    with patch.object(
        session.subprocess, "check_output", return_value=f"123|RUNNING|other|{session.ROOT}\n"
    ):
        with pytest.raises(RuntimeError, match="does not belong"):
            session.enqueue(workspace, session.ROOT / "result.json")
    with patch.object(
        session.subprocess,
        "check_output",
        return_value=f"123|RUNNING|{session.JOB_NAME}|{session.ROOT}\n",
    ):
        session.enqueue(workspace, session.ROOT / "result.json")
        with pytest.raises(FileExistsError, match="already queued"):
            session.enqueue(workspace, session.ROOT / "result.json")


def test_worker_reuses_model_with_new_budget_and_recovers_from_request_error(workspace):
    solver = SimpleNamespace(
        resolved_revision=session.REVISION,
        model=SimpleNamespace(device=SimpleNamespace(type="cuda")),
    )
    cuda = SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: None,
        get_device_name=lambda: "test GPU",
        max_memory_allocated=lambda: 1234,
    )
    requests = []
    for index, budget in enumerate((2048, 512, 1024)):
        path = session.ROOT / f"request-{index}.json"
        session.write_json(
            path,
            {
                "job_id": "123",
                "state": "queued",
                "data": str(workspace),
                "output": str(session.ROOT / f"report-{index}.json"),
                "seed": 42,
                "max_new_tokens": budget,
            },
        )
        requests.append(path)

    def evaluate(data, cached, metadata):
        if cached.max_new_tokens == 512:
            raise ValueError("Bad dataset")
        return {"accuracy": 0.5, "count": 2, "metadata": metadata}

    fake_modules = {
        "torch": SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="test")),
        "transformers": SimpleNamespace(set_seed=Mock()),
    }
    with (
        patch.dict(sys.modules, fake_modules),
        patch.object(session.importlib.metadata, "version", return_value="test"),
        patch("acg_rl.evaluation.HFSolver", return_value=solver) as load,
        patch("acg_rl.evaluation.evaluate", side_effect=evaluate),
    ):
        cached = None
        for path in requests:
            cached = session.process_request(path, cached)
        barrier = threading.Barrier(2)

        def concurrent_evaluate(data, cached, metadata):
            barrier.wait(timeout=5)
            assert cached.max_new_tokens == metadata["max_new_tokens"]
            return {"accuracy": 0.5, "count": 2, "metadata": metadata}

        for index, budget in enumerate((64, 128), start=3):
            path = session.ROOT / f"request-{index}.json"
            session.write_json(
                path,
                {
                    "job_id": "123",
                    "state": "queued",
                    "data": str(workspace),
                    "output": str(session.ROOT / f"report-{index}.json"),
                    "seed": 42,
                    "max_new_tokens": budget,
                },
            )
        with patch("acg_rl.evaluation.evaluate", side_effect=concurrent_evaluate):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(
                    pool.map(
                        lambda index: session.process_request(
                            session.ROOT / f"request-{index}.json", solver
                        ),
                        (3, 4),
                    )
                )
        assert all(result.model is solver.model for result in results)
        assert [
            json.loads((session.ROOT / f"report-{i}.json").read_text())["metadata"][
                "max_new_tokens"
            ]
            for i in (3, 4)
        ] == [64, 128]
        load.assert_called_once()
    assert cached.model is solver.model
    assert solver.max_new_tokens == 2048
    assert [json.loads(p.read_text())["state"] for p in requests] == [
        "completed",
        "failed",
        "completed",
    ]
    assert "Bad dataset" in json.loads(requests[1].read_text())["error"]
    assert (
        json.loads((session.ROOT / "report-2.json").read_text())["metadata"]["max_new_tokens"]
        == 1024
    )


@pytest.mark.parametrize("allocated_cpus,dispatched", [(1, 1), (2, 2)])
def test_worker_stays_alive_after_requests_and_retains_initial_solver(
    workspace, monkeypatch, allocated_cpus, dispatched
):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_NAME", session.JOB_NAME)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", str(allocated_cpus))
    remember()
    session.write_json(session.STATE / "123/settings.json", {"workers": 2})
    for index in range(2):
        session.write_json(session.STATE / "123" / f"request-{index}.json", {"state": "queued"})
    solver = object()
    with (
        patch.object(session, "active_job", return_value="123"),
        patch.object(session, "prepare_solver", return_value=solver),
        patch.object(session, "process_request", return_value=solver) as process,
        patch.object(session.time, "sleep", side_effect=RuntimeError("End test")) as idle,
    ):
        with pytest.raises(RuntimeError, match="End test"):
            session.serve(initial_solver=solver)
    assert process.call_count == dispatched
    assert all(call.args[1] is solver for call in process.call_args_list)
    assert json.loads((session.STATE / "123/ready.json").read_text())["job_id"] == "123"
    idle.assert_called_once_with(2)


def test_completed_status_waits_for_report_visibility_without_resubmission(workspace):
    request = session.ROOT / "request.json"
    output = session.ROOT / "report.json"
    session.write_json(request, {"state": "completed", "output": str(output), "job_id": "123"})
    report = {"count": 1, "accuracy": 0.0}
    with (
        patch.object(
            session.time, "sleep", side_effect=lambda _: session.write_json(output, report)
        ) as sleep,
        patch.object(session.subprocess, "check_output") as slurm,
    ):
        assert session.wait_for_report(request, timeout=5) == report
    sleep.assert_called_once_with(1)
    slurm.assert_not_called()
