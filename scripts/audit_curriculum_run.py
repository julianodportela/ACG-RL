"""Verify a completed real curriculum run before accepting or comparing it."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from acg_rl.curriculum import Benchmarks, FixedTrainingPool
from acg_rl.data import digest, read_tasks
from acg_rl.evaluation import learning_value
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.selectors import Selector
from acg_rl.tasks import parse_answer, reward
from acg_rl.training import summarize_rollouts


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rescore_fractional(report, tasks, scorer, samples_path, prefix):
    """Rescore raw samples and verify a paired report's fractional bookkeeping."""
    require(scorer is not None, "Missing protocol version for sampled reports")
    sample_rows = [json.loads(line) for line in samples_path.read_text().splitlines()]
    grouped = defaultdict(list)
    for sample in sample_rows:
        grouped[sample["task_id"]].append(sample)
        task = tasks[sample["task_id"]]
        rescored = scorer.score(sample["text"], task.answer, task.config)
        require(rescored["reward"] == sample["reward"], f"{prefix} rescore mismatch")
    for row in report["results"]:
        group = grouped[row["id"]]
        require(len(group) == row["samples"], f"{prefix} sample count mismatch")
        require(
            row["correct"] == sum(s["reward"] for s in group),
            f"{prefix} correct tally mismatch",
        )
        require(
            row["score"] == row["correct"] / row["samples"],
            f"{prefix} fractional score mismatch",
        )


def audit(out, benchmarks_path, expected_blocks, require_budget=True):
    b = Benchmarks.load(benchmarks_path)
    cfg, summary = read(out / "curriculum_config.json"), read(out / "curriculum_summary.json")
    run = read(out / "run_config.json")
    require(summary["status"] == "completed", "Training did not complete")
    require(not run["git_dirty"], "Dirty source")
    require(cfg["manifest_sha256"] == b.manifest_sha256, "Benchmark provenance mismatch")
    require(summary["blocks"] == expected_blocks, "Wrong number of feedback blocks")
    require(summary["evaluation_count"] == expected_blocks + 1, "Evaluation count mismatch")
    require(summary["unfinished_block"] is None, "Unfinished block")
    if require_budget:
        require(summary["stop_reason"] == "token_target", "Training token target not reached")
    rows = [json.loads(line) for line in (out / "rollouts.jsonl").read_text().splitlines()]
    journal = [json.loads(line) for line in (out / "cost_journal.jsonl").read_text().splitlines()]
    train = {t.id: t for t in b.training_tasks}
    dev = {t.id: t for t in read_tasks(b.development_path)[1]}
    paired_split = cfg.get("paired_split", "hard_dev")
    if paired_split == "feedback":
        paired_path = Path(cfg["feedback_tasks"])
        paired_sha = cfg["feedback_sha256"]
        scorer = LearningProtocol(version=cfg["protocol_version"])
    else:
        paired_path = b.development_path
        paired_sha = b.development_sha256
        scorer = (
            LearningProtocol(version=cfg["protocol_version"]) if "protocol_version" in cfg else None
        )
    paired_tasks = {t.id: t for t in read_tasks(paired_path)[1]}
    require(not train.keys() & dev.keys(), "Training/development overlap")
    for row in rows:
        t = train[row["task_id"]]
        if scorer is not None:
            require(
                row["reward"] == scorer.score(row["text"], t.answer, t.config)["reward"],
                "Incorrect rollout reward",
            )
        else:
            require(row["reward"] == reward(t, row["text"]), "Incorrect rollout reward")
        require(row["answer"] == list(t.answer), "Incorrect rollout target")
        require(row["config_key"] == t.config.key, "Incorrect rollout configuration")
        require(len(row["completion_ids"]) == row["output_tokens"], "Raw token count mismatch")
        require(math.isfinite(row["advantage"]), "Nonfinite advantage")
    for i, cost in enumerate(journal, 1):
        used = [r for r in rows if r["optimizer_step"] < i]
        require(cost["optimizer_steps"] == i, "Optimizer step sequence mismatch")
        for key, row_key in (("completion", "output_tokens"), ("prompt", "input_tokens")):
            total = sum(r[row_key] for r in used)
            require(cost[f"sampled_{key}_tokens"] == total, "Sampled token count mismatch")
            require(cost[f"optimizer_{key}_tokens"] == total, "Consumed token count mismatch")
        require(cost["sampled_completions"] == len(used), "Completion count mismatch")
    require(len(journal) == summary["optimizer_steps"], "Missing optimizer journal entries")
    require(read(out / "rollout_summary.json") == summarize_rollouts(rows), "Rollout summary drift")
    selector = Selector(b.configs, cfg["strategy"], seed=cfg["selector_seed"])
    pool = FixedTrainingPool(b, cfg["generation_seed"])
    previous, changed = None, False
    evaluated = {}
    for i in range(expected_blocks):
        event = read(out / "blocks" / f"block-{i:04d}.json")
        chosen = selector.sample()
        require(event["config_key"] == chosen.key, "Selector choice mismatch")
        require(event["probabilities_before"] == selector.probabilities(), "Probability mismatch")
        before, after = event["before_checkpoint"], event["after_checkpoint"]
        if previous is not None:
            require(before == previous, "Checkpoint continuity failure")
        for identity, report_key in ((before, "before_report"), (after, "after_report")):
            step = identity["optimizer_step"]
            weights = out / "adapters" / f"step-{step:06d}" / "adapter_model.safetensors"
            require(digest(weights) == identity["adapter_sha256"], "Checkpoint hash mismatch")
            require(
                identity["optimizer_state_step_values"] == ([step] if step else []),
                "Adam state reset",
            )
            report = event[report_key]
            require(report["metadata"]["checkpoint_id"] == identity["id"], "Report identity drift")
            require(report["metadata"]["controller_protocol"] == cfg["protocol"], "Protocol drift")
            require(report["dataset_sha256"] == paired_sha, "Feedback dataset mismatch")
            require(
                {r["id"] for r in report["results"]} == set(paired_tasks),
                "Feedback coverage mismatch",
            )
            if "text" in report["results"][0]:
                # Legacy binary dev reports carry raw text and format diagnostics.
                for row in report["results"]:
                    task = dev[row["id"]]
                    require(
                        row["score"] == reward(task, row["text"]),
                        "Incorrect development score",
                    )
                    require(
                        row["format_valid"] == (parse_answer(row["text"], task.config) is not None),
                        "Incorrect format score",
                    )
            else:
                # Paired reports collapse sampled responses to a fractional score;
                # rescore every raw sample with the recorded protocol.
                role = "feedback" if paired_split == "feedback" else "dev"
                samples_path = out / "evaluations" / f"step-{step:06d}-{role}" / "samples.jsonl"
                rescore_fractional(report, paired_tasks, scorer, samples_path, "Feedback sample")
            evaluated[step] = report
        changed |= before["adapter_sha256"] != after["adapter_sha256"]
        gain = learning_value(
            event["before_report"],
            event["after_report"],
            event["costs"]["sampled_completion_tokens"],
            allowed_splits=(paired_split,),
        )
        require(gain == event["learning_value"], "Selector feedback mismatch")
        selector.update(chosen, gain["gain"])
        require(
            event["probabilities_after"] == selector.probabilities(), "Selector update mismatch"
        )
        block_rows = [
            r
            for r in rows
            if before["optimizer_step"] <= r["optimizer_step"] < after["optimizer_step"]
        ]
        require(
            all(r["config_key"] == chosen.key for r in block_rows), "Mixed block configurations"
        )
        ids = [r["task_id"] for r in block_rows if r["sample_index"] == 0]
        require(ids == event["training_task_ids"], "Block attribution mismatch")
        for start in range(0, len(ids), 4):
            require(
                ids[start : start + 4] == [t.id for t in pool.batch(chosen, 4)],
                "Training pool random-stream mismatch",
            )
        require(
            sum(r["output_tokens"] for r in block_rows)
            == event["costs"]["sampled_completion_tokens"],
            "Block cost mismatch",
        )
        checkpoint = out / f"checkpoint-{after['optimizer_step']}"
        require(
            read(checkpoint / "cost_state.json") == journal[after["optimizer_step"] - 1],
            "Checkpoint token state mismatch",
        )
        require(
            read(checkpoint / "trainer_state.json")["global_step"] == after["optimizer_step"],
            "Saved trainer step mismatch",
        )
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            require((checkpoint / name).is_file(), "Missing optimizer/RNG checkpoint")
        previous = after
    require(changed, "No adapter weights changed in the entire validation")
    if paired_split == "feedback":
        require(
            set(summary.get("dev_reports", {})) == {"baseline", "final"},
            "Missing development evaluations",
        )
    for role, entry in summary.get("dev_reports", {}).items():
        eval_dir = out / "evaluations" / f"step-{entry['optimizer_step']:06d}-dev"
        report = read(eval_dir / "paired.json")
        require(report["split"] == "hard_dev", f"{role} development split mismatch")
        require(
            report["dataset_sha256"] == b.development_sha256,
            f"{role} development dataset mismatch",
        )
        require(
            report["metadata"]["checkpoint_id"] == entry["checkpoint_id"],
            f"{role} development checkpoint identity mismatch",
        )
        require(
            {r["id"] for r in report["results"]} == set(dev),
            f"{role} development coverage mismatch",
        )
        rescore_fractional(report, dev, scorer, eval_dir / "samples.jsonl", f"{role} sample")
        require(
            entry["mean_score"]
            == sum(r["score"] for r in report["results"]) / len(report["results"]),
            f"{role} development mean score mismatch",
        )
        require(
            entry["puzzles"] == len(report["results"]),
            f"{role} development puzzle tally mismatch",
        )
        require(
            entry["input_tokens"] == report["input_tokens"],
            f"{role} development input cost mismatch",
        )
        require(
            entry["output_tokens"] == report["output_tokens"],
            f"{role} development output cost mismatch",
        )
    require(
        summary.get("dev_evaluation_count", 0) == len(summary.get("dev_reports", {})),
        "Development evaluation count mismatch",
    )
    require(summary["selector_state"]["values"] == selector.values, "Final selector state mismatch")
    require(
        sum(v["output_tokens"] for v in evaluated.values()) == summary["evaluation_output_tokens"],
        "Evaluation cost mismatch",
    )
    return dict(
        passed=True,
        blocks=expected_blocks,
        optimizer_steps=len(journal),
        training_rewards_verified=len(rows),
        development_rewards_verified=len(dev) * len(evaluated),
        weights_changed=True,
        optimizer_continuity_verified=True,
        selector_updates_verified=True,
        token_accounting_verified=True,
        source_commit=run["git_revision"],
        final_tests_scored=False,
        sampled_completion_tokens=summary["sampled_completion_tokens"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    result = audit(args.out, args.benchmarks, args.blocks, not args.validation_only)
    (args.out / "independent_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
