"""Freeze the selected adapter and final-test method before GPU evaluation."""

import json
import shutil
from dataclasses import asdict

from acg_rl.data import digest
from acg_rl.pilot import save_json
from acg_rl.pilot_resume import tensor_file_digest


def validate_final_test(adapter, specification, protocol, config, data_root):
    spec = json.loads(specification.read_text())
    if spec["schema_version"] != 1:
        raise ValueError("Unknown final-test specification")
    if set(spec["adapter_files_sha256"]) != {
        "adapter_model.safetensors",
        "adapter_config.json",
        "pilot_identity.json",
    }:
        raise ValueError("Final-test selection must identify the three adapter artifacts")
    expected = dict(
        protocol_sha256=protocol.sha256,
        dataset_manifest_sha256=digest(data_root / "manifest.json"),
        model=config["model"],
        revision=config["revision"],
    )
    for key, value in expected.items():
        if spec[key] != value:
            raise ValueError(f"Frozen final-test method changed: {key}")
    if spec["protocol"] != asdict(protocol):
        raise ValueError("Final-test sampling differs from the selected protocol")
    manifest = json.loads((data_root / "manifest.json").read_text())
    test = manifest["artifacts"]["test"]
    if (test["sha256"], test["count"], test["structures"]) != (
        spec["test_file_sha256"],
        spec["test_puzzles"],
        spec["test_structures"],
    ):
        raise ValueError("Frozen final-test inputs changed")
    if digest(data_root / "test.jsonl") != spec["test_file_sha256"]:
        raise ValueError("Final-test file contents differ from the frozen selection")
    for name in ("adapter_model.safetensors", "adapter_config.json", "pilot_identity.json"):
        path = adapter / name
        if not path.is_file() or digest(path) != spec["adapter_files_sha256"][name]:
            raise ValueError(f"Selected checkpoint artifact changed or is missing: {name}")
    identity = json.loads((adapter / "pilot_identity.json").read_text())
    for key in (*expected, "adapter_tensor_sha256"):
        if identity[key] != spec[key]:
            raise ValueError(f"Selected adapter identity mismatch: {key}")
    if tensor_file_digest(adapter / "adapter_model.safetensors") != spec["adapter_tensor_sha256"]:
        raise ValueError("Selected adapter tensors differ from the frozen checkpoint")
    return dict(
        source_adapter=str(adapter.resolve()),
        specification_sha256=digest(specification),
        specification=spec,
    )


def snapshot_final_test(adapter, specification, selection, out):
    frozen = out / "frozen_adapter"
    frozen.mkdir()
    for name, expected in selection["specification"]["adapter_files_sha256"].items():
        shutil.copyfile(adapter / name, frozen / name)
        if digest(frozen / name) != expected:
            raise ValueError(f"Selected adapter changed while copying: {name}")
    shutil.copyfile(specification, out / "final_test_spec.json")
    if digest(out / "final_test_spec.json") != selection["specification_sha256"]:
        raise ValueError("Final-test specification changed while copying")
    save_json(out / "final_test_selection.json", selection)
    return frozen


def write_final_test_report(out, summary):
    lines = [
        "# Frozen base-versus-adapter final test",
        "",
        f"Status: {summary['status']}. Optimizer updates: {summary['optimizer_updates']}.",
        "",
        "| Model | Correct | Final accuracy | Answer parseable | Strict format | Cap hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, report in summary["evaluations"].items():
        values = report["metrics"]
        rates = " | ".join(
            f"{values[key]:.1%}"
            for key in (
                "final_answer_accuracy",
                "answer_parseable_rate",
                "format_valid_rate",
                "token_limit_rate",
            )
        )
        lines.append(f"| {label} | {values['correct']}/{values['completions']} | {rates} |")
    lines.extend(
        [
            "",
            f"Paired accuracy change: {summary['comparison']['accuracy_change']:+.1%}.",
            "",
            "Per-puzzle and per-structure differences, checkpoint selection, raw responses and "
            "evaluation costs are recorded in summary.json. Responses within puzzle/structure "
            "families are correlated.",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n")
