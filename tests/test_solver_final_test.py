import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from acg_rl.data import digest
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.pilot import prepare_data, save_json
from acg_rl.pilot_final_test import snapshot_final_test, validate_final_test
from acg_rl.pilot_resume import tensor_file_digest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "final_test_runner", ROOT / "scripts/run_solver_pilot.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def final_selection(tmp_path):
    protocol = LearningProtocol()
    data, adapter = tmp_path / "data", tmp_path / "adapter"
    _, _, manifest = prepare_data(data, protocol)
    adapter.mkdir()
    header = json.dumps(
        {"base.lora_A.weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
    ).encode()
    (adapter / "adapter_model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + b"x"
    )
    save_json(adapter / "adapter_config.json", {})
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/solver-pilot-v3.json").read_text()
    )
    identity = dict(
        protocol_sha256=protocol.sha256,
        dataset_manifest_sha256=digest(data / "manifest.json"),
        model=config["model"],
        revision=config["revision"],
        adapter_tensor_sha256=tensor_file_digest(adapter / "adapter_model.safetensors"),
    )
    save_json(adapter / "pilot_identity.json", identity)
    spec = tmp_path / "selection.json"
    save_json(
        spec,
        dict(
            schema_version=1,
            checkpoint_step=50,
            **identity,
            protocol=asdict(protocol),
            test_file_sha256=manifest["artifacts"]["test"]["sha256"],
            test_puzzles=72,
            test_structures=6,
            adapter_files_sha256={path.name: digest(path) for path in adapter.iterdir()},
        ),
    )
    return adapter, spec, protocol, config, data


def test_final_selection_is_frozen_before_model_loading(final_selection, tmp_path):
    adapter, spec, protocol, config, data = final_selection
    selection = validate_final_test(adapter, spec, protocol, config, data)
    out = tmp_path / "out"
    out.mkdir()
    frozen = snapshot_final_test(adapter, spec, selection, out)
    assert frozen != adapter and digest(frozen / "adapter_model.safetensors") == digest(
        adapter / "adapter_model.safetensors"
    )
    assert digest(out / "final_test_spec.json") == digest(spec)
    assert json.loads((out / "final_test_selection.json").read_text()) == selection
    # Later edits to the source path cannot change the job's selected tensors.
    (adapter / "adapter_model.safetensors").write_bytes(b"changed")
    assert (
        tensor_file_digest(frozen / "adapter_model.safetensors")
        == selection["specification"]["adapter_tensor_sha256"]
    )


@pytest.mark.parametrize(
    "change", ["weights", "identity", "protocol", "dataset", "test_file", "model"]
)
def test_final_test_rejects_changed_selection(final_selection, change):
    adapter, spec, protocol, config, data = final_selection
    selected = json.loads(spec.read_text())
    if change == "weights":
        (adapter / "adapter_model.safetensors").write_bytes(b"wrong checkpoint")
    elif change == "identity":
        (adapter / "pilot_identity.json").unlink()
    elif change == "protocol":
        selected["protocol"]["evaluation_samples"] = 4
    elif change == "dataset":
        selected["test_file_sha256"] = "wrong test set"
    elif change == "test_file":
        with (data / "test.jsonl").open("a") as stream:
            stream.write("\n")
    elif change == "model":
        config = dict(config, revision="another model revision")
    save_json(spec, selected)
    with pytest.raises(ValueError):
        validate_final_test(adapter, spec, protocol, config, data)


def test_final_test_prepare_only_freezes_selection_with_zero_updates(
    final_selection, tmp_path, monkeypatch
):
    adapter, spec, protocol, config, data = final_selection
    out, config_path = tmp_path / "plan", tmp_path / "config.json"
    save_json(config_path, config)
    monkeypatch.setattr(
        "sys.argv",
        [
            "pilot",
            "--final-test",
            "--prepare-only",
            "--adapter",
            str(adapter),
            "--final-test-spec",
            str(spec),
            "--config",
            str(config_path),
            "--data-root",
            str(data),
            "--out",
            str(out),
        ],
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Final-test preparation must not generate model responses")

    monkeypatch.setattr(runner, "run_gpu", forbidden)
    runner.main()
    plan = json.loads((out / "plan.json").read_text())
    assert plan["requested_optimizer_updates"] == 0 and not plan["final_tests_scored"]
    assert plan["final_test_selection"]["specification"]["checkpoint_step"] == 50
    assert (out / "frozen_adapter/adapter_model.safetensors").is_file()
