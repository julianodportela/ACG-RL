"""CPU fixtures exercise controller contracts; real GPU validation is separate."""

import copy
import json
import time
from types import SimpleNamespace

import pytest

from acg_rl.budget import TokenBudget
from acg_rl.curriculum import Benchmarks, CurriculumController, FreshTaskStream, TrainerContinuity
from acg_rl.data import prepare, read_tasks
from acg_rl.selectors import Selector
from acg_rl.tasks import TaskConfig
from acg_rl.training import online_training_examples


@pytest.fixture
def benchmarks(tmp_path):
    config = dict(
        seed=1043,
        samples_per_config=1,
        hard_min_length=2,
        grid=dict(length=[2, 3], symbols=[4], max_clues=[6], overlap=[0.0], repeats=[True]),
        ood_holdout=[dict(length=3, symbols=4, max_clues=6, overlap=0.0, repeats=True)],
    )
    # Add a second legal arm without reserving any of its features individually.
    config["grid"]["repeats"] = [False, True]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    prepare(path, tmp_path / "data")
    return Benchmarks.load(tmp_path / "data")


class FixtureBackend:
    """A persistent scalar solver with momentum, plus predetermined dev scores.

    Predetermined scores intentionally disagree with training rewards; this tests
    feedback plumbing, not the learning ability of a language model.
    """

    def __init__(self, benchmarks, scores):
        self.benchmarks, self.scores = benchmarks, scores
        self.model = SimpleNamespace(weight=0.0)
        self.optimizer = SimpleNamespace(state={})
        self.lr_scheduler = object()
        self.state = SimpleNamespace(global_step=0)
        self.evaluations = []
        self.protocol = {"fixture": True, "cap": 2048}
        self.continuity = TrainerContinuity(self)

    def checkpoint(self):
        steps = self.continuity.verify(self)
        return dict(
            id=f"fixture:{self.state.global_step}:{self.model.weight}",
            optimizer_step=self.state.global_step,
            optimizer_state_step_values=steps,
        )

    def update(self):
        old = self.optimizer.state.get("weight", {"step": 0, "momentum": 0.0})
        momentum = 0.5 * old["momentum"] + 1.0
        self.model.weight += momentum
        self.state.global_step += 1
        self.optimizer.state["weight"] = dict(step=self.state.global_step, momentum=momentum)

    def evaluate(self, checkpoint):
        index = len(self.evaluations)
        self.evaluations.append(checkpoint)
        correct = self.scores[index]
        return dict(
            split="hard_dev",
            dataset_sha256=self.benchmarks.development_sha256,
            metadata=dict(checkpoint_id=checkpoint["id"], controller_protocol=self.protocol),
            input_tokens=100,
            output_tokens=10000,
            results=[
                dict(id=task_id, score=int(i < correct))
                for i, task_id in enumerate(sorted(self.benchmarks.development_ids))
            ],
        )


def setup(
    benchmarks,
    strategy="joint",
    steps_per_block=1,
    max_steps=3,
    token_target=100000,
    scores=(1, 2, 1, 1),
    deadline=None,
):
    backend = FixtureBackend(benchmarks, scores)
    controller = CurriculumController(
        benchmarks,
        Selector(benchmarks.configs, strategy, seed=43),
        FreshTaskStream(benchmarks, seed=1043),
        steps_per_block=steps_per_block,
        max_steps=max_steps,
        token_target=token_target,
        protocol=backend.protocol,
        deadline=deadline,
    )
    return controller, backend, TokenBudget(token_target)


def step(controller, backend, budget, evaluator=None, dev_evaluator=None):
    tasks = controller.training_batch(4)
    rows = [
        dict(task_id=t.id, input_tokens=2, output_tokens=3, reward=1)
        for t in tasks
        for _ in range(4)
    ]
    ids = budget.record_generation(rows)
    budget.record_consumption(ids, 32, 48)
    backend.update()
    cost = budget.finish_step(backend.state.global_step)
    return controller.optimizer_step(
        cost,
        backend.checkpoint,
        evaluator or backend.evaluate,
        dev_evaluator=dev_evaluator,
    )


@pytest.mark.parametrize("strategy", ["uniform", "independent", "joint"])
def test_three_blocks_continue_solver_and_optimizer_and_attribute_dev_gain(benchmarks, strategy):
    controller, backend, budget = setup(benchmarks, strategy)
    controller.start(backend.checkpoint(), backend.evaluate)
    for _ in range(3):
        step(controller, backend, budget)
    assert backend.model.weight == 4.25  # 1 + 1.5 + 1.75; resetting momentum gives 3.
    assert backend.optimizer.state["weight"]["step"] == 3
    assert len(backend.evaluations) == 4  # Prior post-report is the next pre-report.
    events = controller.events
    assert [e["learning_value"]["gain"] for e in events] == pytest.approx([1 / 3, -1 / 3, 0])
    for previous, current in zip(events[:-1], events[1:], strict=True):
        assert previous["after_checkpoint"] == current["before_checkpoint"]
        assert previous["after_report"] == current["before_report"]
    for event in events:
        assert event["costs"]["sampled_completion_tokens"] == 48
        assert event["costs"]["sampled_completions"] == 16
        assert len(event["training_task_ids"]) == 4
        assert not set(event["training_task_ids"]) & benchmarks.excluded_ids
        assert event["config_key"] not in benchmarks.ood_keys
        assert sum(event["probabilities_after"]) == pytest.approx(1)
    assert controller.summary()["evaluation_output_tokens"] == 40000
    assert controller.summary()["sampled_completion_tokens"] == 144
    assert controller.summary()["stop_reason"] == "max_steps"
    if strategy == "uniform":
        assert all(e["probabilities_before"] == e["probabilities_after"] for e in events)
    else:
        assert events[0]["probabilities_before"] != events[0]["probabilities_after"]
        assert events[1]["probabilities_before"] != events[1]["probabilities_after"]
    with pytest.raises(RuntimeError, match="restart"):
        controller.start(backend.checkpoint(), backend.evaluate)


def test_deadline_stops_at_the_next_boundary_for_requeue(benchmarks):
    controller, backend, budget = setup(benchmarks, deadline=time.time() - 1)
    controller.start(backend.checkpoint(), backend.evaluate)
    step(controller, backend, budget)
    assert controller.stopped and controller.stopped_for_time
    assert controller.summary()["stop_reason"] == "deadline"
    assert controller.events[-1]["stopped_for_time"] is True


def test_natural_stop_after_deadline_is_not_mislabeled(benchmarks):
    controller, backend, budget = setup(benchmarks, deadline=time.time() - 1, max_steps=1)
    controller.start(backend.checkpoint(), backend.evaluate)
    step(controller, backend, budget)
    assert controller.stopped and not controller.stopped_for_time
    assert controller.summary()["stop_reason"] == "max_steps"


def test_all_zero_gains_are_valid_and_do_not_hide_training_cost(benchmarks):
    controller, backend, budget = setup(benchmarks, scores=(0, 0, 0, 0))
    controller.start(backend.checkpoint(), backend.evaluate)
    for _ in range(3):
        step(controller, backend, budget)
    assert all(e["learning_value"]["gain"] == 0 for e in controller.events)
    assert all(e["probabilities_before"] == e["probabilities_after"] for e in controller.events)
    assert controller.summary()["sampled_completion_tokens"] == 144


@pytest.mark.parametrize(
    "target,max_steps,reason", [(60, 10, "token_target"), (1000, 2, "max_steps")]
)
def test_partial_block_stops_at_update_boundary_and_excludes_eval_cost(
    benchmarks, target, max_steps, reason
):
    controller, backend, budget = setup(
        benchmarks, steps_per_block=3, max_steps=max_steps, token_target=target, scores=(1, 1)
    )
    controller.start(backend.checkpoint(), backend.evaluate)
    assert step(controller, backend, budget) is None
    assert not controller.stopped  # Baseline's 10,000 output tokens never use training budget.
    event = step(controller, backend, budget)
    assert event["partial_block"] and controller.stopped
    assert event["costs"]["sampled_completion_tokens"] == 96
    assert controller.summary()["stop_reason"] == reason
    assert controller.summary()["budget_overshoot_tokens"] == max(0, 96 - target)
    with pytest.raises(RuntimeError, match="active"):
        controller.training_batch(4)


@pytest.mark.parametrize("changed", ["checkpoint", "dataset", "protocol", None])
def test_cached_baseline_reused_only_with_full_identity(benchmarks, changed):
    controller, backend, _ = setup(benchmarks)
    initial = backend.checkpoint()
    cached = backend.evaluate(initial)
    backend.evaluations.clear()
    if changed == "checkpoint":
        cached["metadata"]["checkpoint_id"] = "stale"
    elif changed == "dataset":
        cached["dataset_sha256"] = "stale"
    elif changed == "protocol":
        cached["metadata"]["controller_protocol"] = {"cap": 256}
    controller.start(initial, backend.evaluate, cached_report=cached)
    assert controller.evaluation_count == int(changed is not None)


@pytest.mark.parametrize("split", ["train", "test_id", "test_ood"])
def test_never_accept_final_test_or_training_feedback(benchmarks, split):
    controller, backend, _ = setup(benchmarks)
    report = backend.evaluate(backend.checkpoint())
    report["split"] = split
    with pytest.raises(ValueError, match="mismatch"):
        controller.start(backend.checkpoint(), lambda _: report)


def test_reject_wrong_or_duplicate_development_ids(benchmarks):
    controller, backend, _ = setup(benchmarks)
    report = backend.evaluate(backend.checkpoint())
    report["results"].append(report["results"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        controller.validate_report(report, backend.checkpoint())
    report["results"] = [dict(id="unseen", score=1)]
    with pytest.raises(ValueError, match="exactly"):
        controller.validate_report(report, backend.checkpoint())


def test_fresh_generator_excludes_all_benchmarks_ood_and_previous_training(benchmarks):
    stream = FreshTaskStream(benchmarks, 43)
    ids = [t.id for c in benchmarks.configs for t in stream.batch(c, 4)]
    assert len(set(ids)) == len(ids)
    assert not set(ids) & benchmarks.excluded_ids
    with pytest.raises(ValueError, match="legal"):
        stream.batch(TaskConfig(**json.loads(next(iter(benchmarks.ood_keys)))), 1)


def test_duplicate_source_and_exhausted_space_fail_instead_of_leaking(benchmarks, monkeypatch):
    _, reserved = read_tasks(benchmarks.directory / "train.jsonl")
    monkeypatch.setattr("acg_rl.curriculum.generate", lambda *_: reserved[0])
    stream = FreshTaskStream(benchmarks, 43, max_attempts=2)
    with pytest.raises(RuntimeError, match="exhausted"):
        stream.batch(reserved[0].config, 1)
    controller, backend, _ = setup(benchmarks)
    controller.start(backend.checkpoint(), backend.evaluate)
    controller.active["config"] = reserved[0].config
    controller.stream = SimpleNamespace(batch=lambda *_: [reserved[0]])
    with pytest.raises(ValueError, match="exclude benchmark"):
        controller.training_batch(1)


def test_fresh_stream_reserves_feedback_ids(benchmarks, monkeypatch):
    from acg_rl.tasks import generate

    task = generate(benchmarks.configs[0], 42)
    monkeypatch.setattr("acg_rl.curriculum.generate", lambda *_: task)
    stream = FreshTaskStream(benchmarks, 43, max_attempts=2, reserved_ids={task.id})
    with pytest.raises(RuntimeError, match="exhausted"):
        stream.batch(task.config, 1)


def test_training_batch_rejects_feedback_ids(benchmarks, feedback_path):
    from acg_rl.curriculum import FeedbackSet

    feedback = FeedbackSet.load(feedback_path, benchmarks)
    backend = FixtureBackend(benchmarks, ())
    controller = CurriculumController(
        benchmarks,
        Selector(benchmarks.configs, "joint", seed=43),
        FreshTaskStream(benchmarks, seed=1043),
        steps_per_block=1,
        max_steps=2,
        token_target=100000,
        protocol=backend.protocol,
        feedback=feedback,
    )
    paired = SetEvaluator(backend, "feedback", feedback.sha256, feedback.ids, (3, 5, 2))
    controller.start(backend.checkpoint(), paired)
    leaked = read_tasks(feedback_path)[1][0]
    controller.active["config"] = leaked.config
    controller.stream = SimpleNamespace(batch=lambda *_: [leaked])
    with pytest.raises(ValueError, match="feedback"):
        controller.training_batch(1)


def test_benchmark_checksums_are_mandatory(benchmarks):
    path = benchmarks.directory / "test_id.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        Benchmarks.load(benchmarks.directory)


def test_optimizer_resets_and_unconsumed_rollouts_are_rejected(benchmarks):
    controller, backend, budget = setup(benchmarks)
    controller.start(backend.checkpoint(), backend.evaluate)
    step(controller, backend, budget)
    with pytest.raises(ValueError, match="without resetting"):
        controller.optimizer_step(budget.snapshot(), backend.checkpoint, backend.evaluate)
    cost = budget.snapshot()
    cost["optimizer_steps"] = 2
    cost["sampled_completion_tokens"] += 1
    with pytest.raises(ValueError, match="Consume every"):
        controller.optimizer_step(cost, backend.checkpoint, backend.evaluate)
    original = backend.optimizer
    backend.optimizer = copy.deepcopy(original)
    with pytest.raises(RuntimeError, match="replaced"):
        backend.continuity.verify(backend)
    backend.optimizer = original
    backend.optimizer.state["weight"]["step"] = 0
    with pytest.raises(RuntimeError, match="Adam state"):
        backend.continuity.verify(backend)


def test_provider_replaces_placeholders_preserving_four_sample_groups(benchmarks):
    controller, backend, _ = setup(benchmarks)
    controller.start(backend.checkpoint(), backend.evaluate)
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages[0]["content"])
    inputs = [{"task_id": "placeholder"}] * 16
    rows = online_training_examples(inputs, controller.training_batch, tokenizer)
    assert len(rows) == 16
    assert len({r["task_id"] for r in rows}) == 4
    assert all(r["task_config"] == controller.active["config"].key for r in rows)
    for offset in range(0, 16, 4):
        assert len({r["task_id"] for r in rows[offset : offset + 4]}) == 1
    assert not {r["task_id"] for r in rows} & benchmarks.excluded_ids
    with pytest.raises(ValueError, match="four-sample"):
        online_training_examples(inputs[:3], controller.training_batch, tokenizer)


def test_current_frozen_calibration_exhausts_one_configuration(tmp_path):
    import hashlib
    import tarfile
    from pathlib import Path

    from acg_rl.curriculum import preflight_generation

    archive = (
        Path(__file__).resolve().parents[1] / "results/calibration-2026-10-18/artifacts.tar.gz"
    )
    inventory = json.loads(archive.with_name("inventory.json").read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == inventory["archive_sha256"]
    hashes = {row["path"]: row["sha256"] for row in inventory["files"]}
    with tarfile.open(archive) as stream:
        for name in (
            "manifest.json",
            "train.jsonl",
            "hard_dev.jsonl",
            "test_id.jsonl",
            "test_ood.jsonl",
        ):
            source = "data/calibration-v1/" + name
            raw = stream.extractfile(source).read()
            assert hashlib.sha256(raw).hexdigest() == hashes[source]
            (tmp_path / name).write_bytes(raw)
    report = preflight_generation(Benchmarks.load(tmp_path), 24, 1043)
    assert not report["passed"]
    failures = [row for row in report["configs"] if not row["passed"]]
    assert len(failures) == 1
    config = json.loads(failures[0]["config_key"])
    assert (config["length"], config["symbols"], config["repeats"]) == (3, 3, False)
    assert failures[0]["exact_generator_support"] == 24
    assert failures[0]["exact_nonbenchmark_support"] == 0
    assert report["final_tests_scored"] is False


def test_feasible_preflight_does_not_advance_training_rng_or_remove_arms(benchmarks):
    from acg_rl.curriculum import preflight_generation

    stream = FreshTaskStream(benchmarks, 1043)
    before = stream.state_dict()
    report = preflight_generation(benchmarks, 8, 1043)
    assert report["passed"]
    assert len(report["configs"]) == len(benchmarks.configs)
    assert stream.state_dict() == before


@pytest.fixture
def calibration(tmp_path):
    import hashlib
    import tarfile
    from pathlib import Path

    archive = (
        Path(__file__).resolve().parents[1] / "results/calibration-2026-10-18/artifacts.tar.gz"
    )
    inventory = json.loads(archive.with_name("inventory.json").read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == inventory["archive_sha256"]
    hashes = {row["path"]: row["sha256"] for row in inventory["files"]}
    with tarfile.open(archive) as stream:
        for name in (
            "manifest.json",
            "train.jsonl",
            "hard_dev.jsonl",
            "test_id.jsonl",
            "test_ood.jsonl",
        ):
            source = "data/calibration-v1/" + name
            raw = stream.extractfile(source).read()
            assert hashlib.sha256(raw).hexdigest() == hashes[source]
            (tmp_path / name).write_bytes(raw)
    return Benchmarks.load(tmp_path)


def test_fixed_pool_revisits_train_but_never_heldout_puzzles(calibration):
    from acg_rl.curriculum import FixedTrainingPool

    pool = FixedTrainingPool(calibration, 1043)
    train_ids = {t.id for t in calibration.training_tasks}
    heldout = calibration.excluded_ids - train_ids
    config = next(
        c for c in calibration.configs if (c.length, c.symbols, c.repeats) == (3, 3, False)
    )
    seen = []
    for _ in range(6):
        batch = pool.batch(config, 4)
        assert len({t.id for t in batch}) == 4
        seen.extend(t.id for t in batch)
    assert len(set(seen)) <= 8 < len(seen)
    assert set(seen) <= train_ids and not set(seen) & heldout
    forbidden = TaskConfig(**json.loads(next(iter(calibration.ood_keys))))
    with pytest.raises(ValueError, match="legal"):
        pool.batch(forbidden, 4)


def test_pool_draws_for_a_config_do_not_depend_on_other_config_visits(calibration):
    from acg_rl.curriculum import FixedTrainingPool

    left, right = FixedTrainingPool(calibration, 1043), FixedTrainingPool(calibration, 1043)
    a, b = calibration.configs[:2]
    assert left.batch(a, 4) == right.batch(a, 4)
    left.batch(b, 4)
    left.batch(b, 4)
    assert left.batch(a, 4) == right.batch(a, 4)


@pytest.mark.parametrize("strategy", ["uniform", "joint"])
def test_fixed_pool_controller_preserves_method_and_rejects_heldout_injection(
    calibration, strategy
):
    from acg_rl.curriculum import FixedTrainingPool

    backend = FixtureBackend(calibration, (1, 2, 1, 1))
    selector = Selector(calibration.configs, strategy, seed=43)
    controller = CurriculumController(
        calibration,
        selector,
        FixedTrainingPool(calibration, 1043),
        steps_per_block=1,
        max_steps=3,
        token_target=1000,
        protocol=backend.protocol,
        data_mode="fixed-pool",
    )
    controller.start(backend.checkpoint(), backend.evaluate)
    budget = TokenBudget(1000)
    for _ in range(3):
        event = step(controller, backend, budget)
        if event["block"] == 0 and strategy == "joint":
            assert selector.values[event["config_key"]] == pytest.approx(0.2 / 56)
    assert controller.summary()["data_mode"] == "fixed-pool"
    assert sum(controller.summary()["task_exposures"].values()) == 12
    assert backend.model.weight == 4.25
    if strategy == "uniform":
        assert not selector.values
        assert all(e["probabilities_after"] == [1 / 7] * 7 for e in controller.events)
    # Even if a faulty pool supplies a legal configuration, held-out IDs must fail.
    _, dev = read_tasks(calibration.development_path)
    controller.stopped = False
    controller.active = dict(config=dev[0].config, generated_ids=[])
    controller.stream.batch = lambda *_: [dev[0]]
    with pytest.raises(ValueError, match="only frozen train IDs"):
        controller.training_batch(1)


def test_feedback_milestones_are_absolute_tokens_not_drifting_block_lengths(benchmarks):
    controller, backend, budget = setup(benchmarks, max_steps=4, token_target=192)
    controller.tokens_per_block = 64
    controller.start(backend.checkpoint(), backend.evaluate)
    assert step(controller, backend, budget) is None
    for _ in range(3):
        step(controller, backend, budget)
    assert [e["scheduled_token_boundary"] for e in controller.events] == [64, 128, 192]
    assert [e["cumulative_costs"]["sampled_completion_tokens"] for e in controller.events] == [
        96,
        144,
        192,
    ]
    assert [e["costs"]["sampled_completion_tokens"] for e in controller.events] == [96, 48, 48]
    assert controller.evaluation_count == 4
    assert controller.summary()["stop_reason"] == "token_target"


def test_prepared_comparison_changes_only_selector_and_output(calibration, tmp_path):
    import runpy
    from pathlib import Path

    module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/prepare_joint_comparison.py")
    )
    plan = module["prepare"](calibration.directory, tmp_path / "runs")
    assert plan["status"] == "prepared-not-submitted"
    assert plan["feedback_token_milestones"] == [40000, 80000, 120000]
    configs = []
    for arm in plan["arms"]:
        command = arm["command"][2:]
        options = dict(zip(command[::2], command[1::2], strict=True))
        assert options.pop("--strategy") == arm["strategy"]
        options.pop("--out")
        configs.append(options)
    assert configs[0] == configs[1]
    assert configs[0]["--data-mode"] == "fixed-pool"
    assert not (tmp_path / "runs").exists()  # Preparation executes neither arm.


def test_smoke_subset_is_balanced_and_does_not_change_training(calibration, tmp_path):
    import importlib.util
    from pathlib import Path

    from acg_rl.data import digest

    path = Path(__file__).resolve().parents[1] / "scripts/prepare_curriculum_smoke.py"
    spec = importlib.util.spec_from_file_location("prepare_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "smoke"
    module.prepare(calibration.directory, target)
    smoke = Benchmarks.load(target)
    assert len(smoke.development_ids) == 14
    assert smoke.development_ids < calibration.development_ids
    assert digest(target / "train.jsonl") == digest(calibration.directory / "train.jsonl")
    _, tasks = read_tasks(smoke.development_path)
    assert all(sum(t.config == c for t in tasks) == 2 for c in smoke.configs)
    assert not {t.id for t in smoke.training_tasks} & calibration.development_ids
    with pytest.raises(FileExistsError):
        module.prepare(calibration.directory, target)


@pytest.fixture
def feedback_path(benchmarks, tmp_path):
    from acg_rl.tasks import generate

    tasks = []
    for seed in range(9000, 9040):
        task = generate(benchmarks.configs[seed % len(benchmarks.configs)], seed)
        if task.id not in benchmarks.excluded_ids and task.id not in {t.id for t in tasks}:
            tasks.append(task)
        if len(tasks) == 6:
            break
    path = tmp_path / "feedback.jsonl"
    path.write_text(
        "".join(json.dumps(dict(split="feedback", **t.to_dict())) + "\n" for t in tasks)
    )
    return path


def test_feedback_set_requires_label_disjoint_ids_and_legal_configs(benchmarks, feedback_path):
    from acg_rl.curriculum import FeedbackSet

    feedback = FeedbackSet.load(feedback_path, benchmarks)
    assert feedback.ids and not feedback.ids & benchmarks.excluded_ids
    raw = json.loads(feedback_path.read_text().splitlines()[0])
    dev = benchmarks.directory / "hard_dev.jsonl"
    bad = tmp_path / "bad.jsonl" if (tmp_path := feedback_path.parent) else None
    bad.write_text(json.dumps(dict(raw, split="train")) + "\n")
    with pytest.raises(ValueError, match="split 'feedback'"):
        FeedbackSet.load(bad, benchmarks)
    _, dev_tasks = read_tasks(dev)
    bad.write_text(json.dumps(dict(split="feedback", **dev_tasks[0].to_dict())) + "\n")
    with pytest.raises(ValueError, match="disjoint"):
        FeedbackSet.load(bad, benchmarks)
    ood = TaskConfig(**json.loads(next(iter(benchmarks.ood_keys))))
    from acg_rl.tasks import generate

    bad.write_text(json.dumps(dict(split="feedback", **generate(ood, 9100).to_dict())) + "\n")
    with pytest.raises(ValueError, match="legal"):
        FeedbackSet.load(bad, benchmarks)


class SetEvaluator:
    """Deterministic per-puzzle fractional scores for one frozen task set."""

    def __init__(self, backend, split, sha256, ids, scores):
        self.backend, self.split, self.sha256 = backend, split, sha256
        self.ids, self.scores = sorted(ids), scores
        self.calls = []

    def __call__(self, checkpoint):
        index = len(self.calls)
        self.calls.append(checkpoint)
        correct = self.scores[index]
        return dict(
            split=self.split,
            dataset_sha256=self.sha256,
            metadata=dict(
                checkpoint_id=checkpoint["id"], controller_protocol=self.backend.protocol
            ),
            input_tokens=10,
            output_tokens=100,
            results=[
                dict(id=task_id, score=float(i < correct)) for i, task_id in enumerate(self.ids)
            ],
        )


def test_feedback_set_decouples_selector_feedback_from_development(benchmarks, feedback_path):
    from acg_rl.curriculum import FeedbackSet

    feedback = FeedbackSet.load(feedback_path, benchmarks)
    backend = FixtureBackend(benchmarks, ())
    controller = CurriculumController(
        benchmarks,
        Selector(benchmarks.configs, "joint", seed=43),
        FreshTaskStream(benchmarks, seed=1043),
        steps_per_block=1,
        max_steps=2,
        token_target=100000,
        protocol=backend.protocol,
        feedback=feedback,
    )
    paired = SetEvaluator(backend, "feedback", feedback.sha256, feedback.ids, (3, 5, 2))
    dev = SetEvaluator(
        backend, "hard_dev", benchmarks.development_sha256, benchmarks.development_ids, (1, 1)
    )
    budget = TokenBudget(100000)
    controller.start(backend.checkpoint(), paired, dev_evaluator=dev)
    step(controller, backend, budget, evaluator=paired)
    step(controller, backend, budget, evaluator=paired, dev_evaluator=dev)
    for event in controller.events:
        assert event["before_report"]["split"] == event["after_report"]["split"] == "feedback"
        assert event["before_report"]["dataset_sha256"] == feedback.sha256
        assert {r["id"] for r in event["after_report"]["results"]} == feedback.ids
    assert controller.evaluation_count == 3
    assert controller.evaluation_output_tokens == 300
    assert controller.dev_evaluation_count == 2
    assert controller.dev_evaluation_output_tokens == 200
    summary = controller.summary()
    assert summary["feedback_set"]["puzzle_count"] == len(feedback.ids)
    assert set(summary["dev_reports"]) == {"baseline", "final"}
    assert summary["dev_reports"]["baseline"]["mean_score"] == 1 / len(benchmarks.development_ids)
    legacy, legacy_backend, _ = setup(benchmarks)
    with pytest.raises(ValueError, match="separate feedback set"):
        legacy.start(legacy_backend.checkpoint(), lambda _: None, dev_evaluator=lambda _: None)


def test_paired_feedback_gain_uses_fractional_scores(benchmarks, feedback_path):
    from acg_rl.curriculum import FeedbackSet

    feedback = FeedbackSet.load(feedback_path, benchmarks)
    backend = FixtureBackend(benchmarks, ())
    controller = CurriculumController(
        benchmarks,
        Selector(benchmarks.configs, "uniform", seed=43),
        FreshTaskStream(benchmarks, seed=1043),
        steps_per_block=1,
        max_steps=1,
        token_target=100000,
        protocol=backend.protocol,
        feedback=feedback,
    )

    def fraction(score):
        def call(checkpoint):
            return dict(
                split="feedback",
                dataset_sha256=feedback.sha256,
                metadata=dict(checkpoint_id=checkpoint["id"], controller_protocol=backend.protocol),
                input_tokens=10,
                output_tokens=100,
                results=[dict(id=tid, score=score) for tid in feedback.ids],
            )

        return call

    controller.start(backend.checkpoint(), fraction(0.25))
    step(controller, backend, budget=TokenBudget(100000), evaluator=fraction(0.75))
    assert controller.events[0]["learning_value"]["gain"] == pytest.approx(0.5)


def test_online_training_examples_render_protocol_prompts(benchmarks):
    from acg_rl.learning_protocol import LearningProtocol

    class StubTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            return {"input_ids": [0] * len(text.split())}

    controller, backend, _ = setup(benchmarks)
    controller.start(backend.checkpoint(), backend.evaluate)
    protocol = LearningProtocol(version="curriculum-v1")
    inputs = [{"task_id": "placeholder"}] * 16
    rows = online_training_examples(inputs, controller.training_batch, StubTokenizer(), protocol)
    assert len(rows) == 16
    assert all("tagged code in your final response" in row["prompt"] for row in rows)
    plain = online_training_examples(inputs, controller.training_batch, StubTokenizer())
    assert all("tagged code in your final response" not in row["prompt"] for row in plain)
    assert rows[0]["task_config"] == plain[0]["task_config"]


def test_paired_report_collapses_samples_to_fractional_scores(tmp_path):
    import json as jsonlib

    from acg_rl.pilot_runtime import paired_report

    out = tmp_path / "eval"
    out.mkdir()
    (out / "report.json").write_text(
        jsonlib.dumps(
            dict(
                status="completed",
                protocol_sha256="p",
                evaluation_seed=144,
                evaluation_batching="one prompt, 2 sampled responses",
            )
        )
    )
    rows = [
        dict(task_id="a", config_key="c", reward=1.0, input_tokens=5, output_tokens=10),
        dict(task_id="a", config_key="c", reward=0.0, input_tokens=5, output_tokens=12),
        dict(task_id="b", config_key="c", reward=0.0, input_tokens=6, output_tokens=8),
        dict(task_id="b", config_key="c", reward=0.0, input_tokens=6, output_tokens=9),
    ]
    (out / "samples.jsonl").write_text("".join(jsonlib.dumps(r) + "\n" for r in rows))
    report = paired_report(
        out, split="feedback", dataset_sha256="d", metadata=dict(checkpoint_id="ck")
    )
    by_id = {r["id"]: r for r in report["results"]}
    assert by_id["a"]["score"] == 0.5 and by_id["a"]["samples"] == 2
    assert by_id["b"]["score"] == 0.0
    assert report["output_tokens"] == 39 and report["input_tokens"] == 22
    assert report["metadata"]["evaluation_seed"] == 144
    (out / "report.json").write_text(
        jsonlib.dumps(dict(status="incomplete", stop_reason="sampled_token_limit"))
    )
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        paired_report(out, split="feedback", dataset_sha256="d", metadata={})
