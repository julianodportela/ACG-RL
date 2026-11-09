"""Frozen active-five subset and strict paired comparison helpers."""

import json
from collections import Counter
from pathlib import Path

from acg_rl.data import digest, read_tasks
from acg_rl.evaluation import learning_value
from acg_rl.tasks import TaskConfig

TRAIN_SHA256 = "7880ce74988cbc49ba7bbda86d0973cd5a77a4a029730b33638be1eeac773878"
DEV_SHA256 = "88031b20fff72f86a5ef7958cbf2761c039c4ba8fac8f20d5b1c97d2cf3d79d3"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXCLUDED_KEYS = {
    TaskConfig(length=3, symbols=symbols, repeats=repeats, max_clues=6).key
    for symbols, repeats in [(4, False), (3, True)]
}
PROTOCOL_FIELDS = (
    "backend",
    "resolved_revision",
    "seed",
    "max_new_tokens",
    "prompt_version",
    "enable_thinking",
    "do_sample",
    "gpu",
    "dtype",
    "attention_implementation",
    "cudnn_sdp_enabled",
    "workers",
    "packages",
    "cuda",
    "device_capability",
    "flash_sdp_enabled",
    "mem_efficient_sdp_enabled",
    "math_sdp_enabled",
    "allow_tf32",
    "prompt_tokenization_sha256",
)


def prepare_active5(source: Path, out: Path) -> dict:
    if digest(source) != TRAIN_SHA256:
        raise ValueError("Expected the frozen calibration training dataset hash")
    split, tasks = read_tasks(source)
    counts = Counter(t.config.key for t in tasks)
    if split != "train" or len(tasks) != 56 or len(counts) != 7 or set(counts.values()) != {8}:
        raise ValueError("Expected seven training configurations with eight puzzles each")
    if not EXCLUDED_KEYS <= counts.keys():
        raise ValueError("Missing predeclared excluded configurations")
    lines = source.read_text().splitlines(keepends=True)
    retained = [
        line for line in lines if TaskConfig(**json.loads(line)["config"]).key not in EXCLUDED_KEYS
    ]
    out.mkdir(parents=True, exist_ok=False)
    target = out / "train.jsonl"
    target.write_text("".join(retained))
    manifest = dict(
        source_sha256=digest(source),
        subset_sha256=digest(target),
        count=len(retained),
        included_config_keys=sorted(counts.keys() - EXCLUDED_KEYS),
        excluded_config_keys=sorted(EXCLUDED_KEYS),
        task_ids=[t.id for t in tasks if t.config.key not in EXCLUDED_KEYS],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_protocol(before: dict, after: dict):
    for key in PROTOCOL_FIELDS:
        left, right = before.get("metadata", {}), after.get("metadata", {})
        if key not in left or key not in right or left[key] is None or left[key] != right[key]:
            raise ValueError(f"Missing or mismatched evaluation protocol: {key}")
    if before["git_revision"] != after["git_revision"] or before["git_dirty"] or after["git_dirty"]:
        raise ValueError("Paired evaluation requires the same clean code revision")
    if before["dataset_sha256"] != after["dataset_sha256"]:
        raise ValueError("Paired evaluation requires the same frozen dataset")


def compare_control(before: dict, after: dict) -> dict:
    check_protocol(before, after)
    learning_value(before, after, 1)  # Also validates split, IDs, and binary scores.
    left = {r["id"]: r for r in before["results"]}
    right = {r["id"]: r for r in after["results"]}
    differences = [
        key
        for key in left
        if any(
            left[key][field] != right[key][field]
            for field in ("text", "score", "format_valid", "input_tokens", "output_tokens")
        )
    ]
    return {"passed": not differences, "count": len(left), "different_ids": differences}


def summarize_pair(before: dict, after: dict, training: dict) -> dict:
    check_protocol(before, after)
    if before["dataset_sha256"] != DEV_SHA256:
        raise ValueError("Accepted comparisons require full frozen development data")
    tokens = training["sampled_completion_tokens"]
    slices = {}
    for name, keys in (
        ("all", None),
        ("retained", {r["config_key"] for r in before["results"]} - EXCLUDED_KEYS),
        ("excluded", EXCLUDED_KEYS),
    ):
        reports = [
            {
                **report,
                "results": [
                    r for r in report["results"] if keys is None or r["config_key"] in keys
                ],
            }
            for report in (before, after)
        ]
        value = learning_value(*reports, tokens)
        value.update(
            before_correct=sum(r["score"] for r in reports[0]["results"]),
            after_correct=sum(r["score"] for r in reports[1]["results"]),
        )
        slices[name] = value
    return {
        "slices": slices,
        "sampled_completion_tokens": tokens,
        "budget_complete": training["budget_complete"],
        "stop_reason": training["stop_reason"],
        "mixed_groups_per_100k_tokens": training["group_counts"]["mixed"] * 100_000 / tokens,
        "before_format_valid": sum(r["format_valid"] for r in before["results"]),
        "after_format_valid": sum(r["format_valid"] for r in after["results"]),
        "before_cap_hits": sum(
            r["output_tokens"] == before["metadata"]["max_new_tokens"] for r in before["results"]
        ),
        "after_cap_hits": sum(
            r["output_tokens"] == after["metadata"]["max_new_tokens"] for r in after["results"]
        ),
    }
