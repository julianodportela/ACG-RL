"""Prepare (never submit) a joint-vs-uniform fixed-pool Mastermind pilot."""

import argparse
import json
import subprocess
from pathlib import Path

from acg_rl.comparison import DEV_SHA256, MODEL_REVISION, TRAIN_SHA256
from acg_rl.curriculum import Benchmarks, FixedTrainingPool
from acg_rl.data import digest
from acg_rl.evaluation import save_report
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.selectors import Selector

SELECTOR_SHA256 = "ac5b86e956a8531690349746e52ab676e6621d1ad55156cc6ed792c8c6c3ce5e"


def prepare(benchmarks_path, runs_root):
    benchmarks = Benchmarks.load(benchmarks_path)
    pool = FixedTrainingPool(benchmarks, 1043)
    manifest = json.loads((benchmarks_path / "manifest.json").read_text())
    train_hash = digest(benchmarks_path / manifest["artifacts"]["train"]["file"])
    if train_hash != TRAIN_SHA256 or benchmarks.development_sha256 != DEV_SHA256:
        raise ValueError(
            "This pilot plan requires the frozen calibration-v1 train/development data"
        )
    if len(pool.tasks) != 7 or {len(v) for v in pool.tasks.values()} != {8}:
        raise ValueError("Both arms must use all seven configurations and all 56 training puzzles")
    selector_path = Path(__file__).resolve().parents[1] / "src/acg_rl/selectors.py"
    if digest(selector_path) != SELECTOR_SHA256:
        raise ValueError("Selector differs from Juliano's original repository prototype")
    protocol = LearningProtocol(version="curriculum-v1")
    arms = []
    for strategy in ("uniform", "joint"):
        command = [
            "python",
            "scripts/train_curriculum.py",
            "--benchmarks",
            str(benchmarks_path),
            "--out",
            str(runs_root / strategy),
            "--strategy",
            strategy,
            "--data-mode",
            "fixed-pool",
            "--seed",
            "43",
            "--selector-seed",
            "43",
            "--generation-seed",
            "1043",
            "--revision",
            MODEL_REVISION,
            "--lr-scheduler-type",
            "constant",
            "--protocol-version",
            protocol.version,
            "--max-completion-length",
            str(protocol.max_completion_length),
            "--temperature",
            str(protocol.temperature),
            "--top-p",
            str(protocol.top_p),
            "--top-k",
            str(protocol.top_k),
            "--steps",
            "12",
            "--target-completion-tokens",
            "120000",
            "--tokens-per-block",
            "40000",
        ]
        arms.append(
            dict(
                strategy=strategy,
                command=command,
                initial_selector=Selector(benchmarks.configs, strategy, seed=43).state_dict(),
            )
        )
    return dict(
        experiment="joint-vs-uniform-fixed-pool-v1",
        status="prepared-not-submitted",
        purpose="Operational paired pilot, not a multi-seed effectiveness result",
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        method_origin_commit="513de5a",
        selector_sha256=SELECTOR_SHA256,
        train_sha256=train_hash,
        development_sha256=benchmarks.development_sha256,
        manifest_sha256=benchmarks.manifest_sha256,
        data_mode="fixed-pool",
        protocol_change="Reuse frozen TRAIN puzzles across batches; no fresh-only requirement. "
        "Hold development/test exclusions and all seven configurations fixed. "
        "Arms run under the curriculum-v1 protocol: native-thinking prompts and "
        "sampled (not greedy) evaluation.",
        arms=arms,
        feedback_token_milestones=[40000, 80000, 120000],
        evaluation_count_per_completed_arm=4,
        minimum_complete_blocks=3,
        max_optimizer_steps=12,
        training_budget="120000 sampled completion tokens per arm, stop at optimizer boundary",
        token_match_rule="Report actual overshoot; if arm token totals differ by >5% of the "
        "larger total, label cost-unmatched and make no matched-budget win claim.",
        evaluation_cost_rule="Both arms run baseline and every feedback evaluation, including "
        "uniform. Report evaluation tokens and allocated GPU time separately.",
        constraints=[
            "Do not submit while job 30166064 is running or modify its checkout.",
            "No GPU launch is authorized by this generated plan; "
            "retain the existing six-hour ceiling.",
            "Require real multi-block GPU smoke validation before accepting a paired result.",
            "Use the same GPU type/runtime and fresh identical solver initialization in each arm.",
            "Preserve each arm's solver/optimizer state across blocks; "
            "never transfer state across arms.",
            "Never score final tests. Development feedback is adaptively reused, not a final test.",
            "Do not change rewards, drop hard configurations, "
            "or tune selector parameters after outcomes.",
        ],
        interpretation="Tests this repository joint-selector prototype against uniform selection. "
        "Does not establish nonlinear interaction benefits or general dataset-selection "
        "superiority; those require independent/scalar controls and fresh evaluation.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.benchmarks, args.runs_root)
    save_report(plan, args.out)
    print(f"Prepared {args.out}; no jobs submitted.")


if __name__ == "__main__":
    main()
