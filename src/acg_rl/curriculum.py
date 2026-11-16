"""CPU-testable curriculum state machine; solver/optimizer ownership stays in the trainer."""

import copy
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from acg_rl.data import digest, read_tasks
from acg_rl.evaluation import learning_value
from acg_rl.tasks import Clue, Task, TaskConfig, code_space, feedback, generate


class TrainerContinuity:
    """Fail if the live solver, optimizer, scheduler or Adam step state is reset."""

    def __init__(self, trainer):
        self.objects = (trainer.model, trainer.optimizer, trainer.lr_scheduler)

    def verify(self, trainer):
        current = (trainer.model, trainer.optimizer, trainer.lr_scheduler)
        if any(a is not b for a, b in zip(self.objects, current, strict=True)):
            raise RuntimeError("Solver, optimizer or scheduler was replaced between blocks")
        steps = sorted({int(v["step"]) for v in trainer.optimizer.state.values() if "step" in v})
        expected = [] if trainer.state.global_step == 0 else [trainer.state.global_step]
        if steps != expected:
            raise RuntimeError("Adam state does not continue through every optimizer step")
        return steps


@dataclass
class Benchmarks:
    directory: Path
    manifest_sha256: str
    development_sha256: str
    development_ids: set[str]
    excluded_ids: set[str]
    configs: list[TaskConfig]
    ood_keys: set[str]

    @classmethod
    def load(cls, directory: Path):
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        legal = manifest["train_config_keys"]
        ood = set(manifest["ood_config_keys"])
        if not legal or len(set(legal)) != len(legal) or not ood or set(legal) & ood:
            raise ValueError(
                "Manifest must separate legal training and reserved OOD configurations"
            )
        seen, dev_ids = set(), set()
        for split in ("train", "hard_dev", "test_id", "test_ood"):
            entry = manifest["artifacts"][split]
            if Path(entry["file"]).name != entry["file"]:
                raise ValueError("Manifest files must be inside the benchmark directory")
            path = directory / entry["file"]
            if digest(path) != entry["sha256"]:
                raise ValueError(f"Benchmark checksum mismatch: {split}")
            label, tasks = read_tasks(path)
            ids = {task.id for task in tasks}
            keys = {task.config.key for task in tasks}
            allowed = ood if split == "test_ood" else set(legal)
            if label != split or len(tasks) != entry["count"] or not keys <= allowed:
                raise ValueError(f"Benchmark split/configuration mismatch: {split}")
            if seen & ids:
                raise ValueError("Benchmark puzzle IDs overlap across splits")
            seen.update(ids)
            if split == "hard_dev":
                dev_ids = ids
                dev_path = path
        return cls(
            directory,
            digest(manifest_path),
            digest(dev_path),
            dev_ids,
            seen,
            [TaskConfig(**json.loads(key)) for key in legal],
            ood,
        )

    @property
    def development_path(self):
        manifest = json.loads((self.directory / "manifest.json").read_text())
        return self.directory / manifest["artifacts"]["hard_dev"]["file"]

    @property
    def training_tasks(self):
        path = self.directory / "manifest.json"
        if digest(path) != self.manifest_sha256:
            raise ValueError("Benchmark manifest changed after validation")
        entry = json.loads(path.read_text())["artifacts"]["train"]
        path = self.directory / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError("Training pool changed after validation")
        return read_tasks(path)[1]


@dataclass
class FeedbackSet:
    """Frozen puzzles used for paired selector feedback, disjoint from every benchmark split."""

    path: Path
    sha256: str
    ids: set[str]

    @classmethod
    def load(cls, path: Path, benchmarks: Benchmarks):
        label, tasks = read_tasks(path)
        if label != "feedback":
            raise ValueError("Feedback tasks must be labeled with split 'feedback'")
        ids = {task.id for task in tasks}
        # excluded_ids covers every split, including the fixed training pool.
        if ids & benchmarks.excluded_ids:
            raise ValueError("Feedback puzzles must be disjoint from every benchmark split")
        legal = {config.key for config in benchmarks.configs}
        if not {task.config.key for task in tasks} <= legal:
            raise ValueError("Feedback puzzles must use legal training configurations")
        return cls(path, digest(path), ids)


class FixedTrainingPool:
    """Explicit fixed-dataset variant: revisit train rows, never held-out puzzles.

    Each config has an independent random stream. The nth visit to a config draws
    the same tasks in both arms, regardless of visits to other configurations.
    Draw distinct prompts within a generation batch; reuse across batches is allowed.
    """

    def __init__(self, benchmarks: Benchmarks, seed: int):
        self.tasks = {c.key: [] for c in benchmarks.configs}
        for task in benchmarks.training_tasks:
            self.tasks[task.config.key].append(task)
        if any(len(tasks) < 4 for tasks in self.tasks.values()):
            raise ValueError("Every legal configuration needs at least four training puzzles")
        self.rngs = {
            key: random.Random(int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16))
            for key in self.tasks
        }

    def batch(self, config, count):
        if config.key not in self.tasks or type(count) is not int or count < 1:
            raise ValueError("Select only legal training configurations and positive batch sizes")
        if count > len(self.tasks[config.key]):
            raise ValueError("Cannot duplicate a training puzzle within a generation batch")
        return self.rngs[config.key].sample(self.tasks[config.key], count)

    def state_dict(self):
        return dict(mode="fixed-pool", rng_states={k: r.getstate() for k, r in self.rngs.items()})


class FreshTaskStream:
    def __init__(
        self,
        benchmarks: Benchmarks,
        seed: int,
        max_attempts: int = 1000,
        reserved_ids=None,
    ):
        if max_attempts < 1:
            raise ValueError("Generation attempts must be positive")
        self.legal_keys = {config.key for config in benchmarks.configs}
        self.ood_keys = set(benchmarks.ood_keys)
        self.used_ids = set(benchmarks.excluded_ids) | set(reserved_ids or ())
        self.rng = random.Random(seed)
        self.max_attempts = max_attempts

    def batch(self, config: TaskConfig, count: int):
        if config.key not in self.legal_keys or config.key in self.ood_keys or count < 1:
            raise ValueError("Generate only from legal training configurations")
        tasks = []
        for _ in range(count):
            for _ in range(self.max_attempts):
                try:
                    task = generate(config, self.rng.getrandbits(64))
                except RuntimeError:
                    continue
                if task.id not in self.used_ids:
                    self.used_ids.add(task.id)
                    tasks.append(task)
                    break
            else:
                raise RuntimeError("Fresh task space exhausted; never reuse benchmark puzzles")
        return tasks

    def state_dict(self):
        return {"used_ids": sorted(self.used_ids), "rng_state": self.rng.getstate()}


def small_generator_support(config):
    """Enumerate canonical outputs of the current generator for <=6 secret codes.

    Follow exactly its legal transitions: no answer-revealing or repeated guess,
    every clue strictly reduces candidates, and stop at the first unique solution.
    Larger spaces return None rather than an unbounded enumeration.
    """
    universe = code_space(config.length, config.symbols, config.repeats)
    if len(universe) > 6:
        return None
    ids = set()
    for answer in universe:

        def visit(candidates, clues, answer=answer):
            if len(candidates) == 1:
                ids.add(Task(config, tuple(clues), answer).id)
                return
            if len(clues) == config.max_clues:
                return
            for guess in universe:
                if guess == answer or any(c.guess == guess for c in clues):
                    continue
                result = feedback(answer, guess)
                narrowed = [c for c in candidates if feedback(c, guess) == result]
                if len(narrowed) < len(candidates):
                    visit(narrowed, [*clues, Clue(guess, *result)])

        visit(universe, [])
    return ids


def preflight_generation(benchmarks, required_per_config, seed, reserved_ids=None):
    """Check data feasibility on CPU before loading a model or allocating a GPU.

    This probes enough unique tasks for one arm to occupy the entire bounded run.
    It does not consume the live training stream or silently remove failing arms.
    """
    if type(required_per_config) is not int or required_per_config < 1:
        raise ValueError("Preflight task count must be a positive integer")
    rows = []
    for config in benchmarks.configs:
        stream = FreshTaskStream(benchmarks, seed, reserved_ids=reserved_ids)
        available, failure = 0, None
        support = small_generator_support(config)
        exact_remaining = None if support is None else len(support - benchmarks.excluded_ids)
        if exact_remaining is not None and exact_remaining < required_per_config:
            failure = "Exact generator support cannot supply the requested fresh tasks"
        else:
            try:
                for _ in range(required_per_config):
                    stream.batch(config, 1)
                    available += 1
            except RuntimeError as exc:
                failure = str(exc)
        rows.append(
            dict(
                config_key=config.key,
                requested_unique_tasks=required_per_config,
                sampled_unique_tasks=available,
                exact_generator_support=None if support is None else len(support),
                exact_nonbenchmark_support=exact_remaining,
                passed=failure is None,
                failure=failure,
            )
        )
    return dict(
        passed=all(r["passed"] for r in rows),
        configs=rows,
        excluded_ids=len(benchmarks.excluded_ids),
        manifest_sha256=benchmarks.manifest_sha256,
        development_sha256=benchmarks.development_sha256,
        final_tests_scored=False,
    )


class CurriculumController:
    """Attribute each contiguous, single-config block to its paired development gain.

    Call start once, training_batch only at a real rollout-generation boundary,
    and optimizer_step after each completed update. The same backend must own
    model, optimizer, scheduler and RNG for the entire run.
    """

    COST_KEYS = (
        "sampled_completion_tokens",
        "sampled_prompt_tokens",
        "optimizer_completion_tokens",
        "optimizer_prompt_tokens",
        "sampled_completions",
        "consumed_completions",
        "optimizer_steps",
    )

    def __init__(
        self,
        benchmarks,
        selector,
        stream,
        *,
        steps_per_block,
        max_steps,
        token_target,
        protocol,
        event_sink=None,
        data_mode="fresh",
        tokens_per_block=None,
        feedback=None,
        deadline=None,
    ):
        if selector.strategy not in {"uniform", "independent", "joint"}:
            raise ValueError("Controller supports uniform, independent and joint strategies")
        if {c.key for c in selector.configs} != {c.key for c in benchmarks.configs}:
            raise ValueError("Selector must cover exactly the legal training configurations")
        if any(type(n) is not int or n < 1 for n in (steps_per_block, max_steps, token_target)):
            raise ValueError("Block size, step limit and token target must be positive")
        if data_mode not in {"fresh", "fixed-pool"}:
            raise ValueError("Unknown curriculum data mode")
        if data_mode == "fixed-pool" and not isinstance(stream, FixedTrainingPool):
            raise ValueError("Fixed-pool mode requires a validated training pool")
        if feedback is not None and not isinstance(feedback, FeedbackSet):
            raise ValueError("Feedback must come from a validated feedback task file")
        if tokens_per_block is not None and (
            type(tokens_per_block) is not int or tokens_per_block < 1
        ):
            raise ValueError("Block token interval must be a positive integer")
        self.data_mode, self.tokens_per_block = data_mode, tokens_per_block
        self.allowed_training_ids = (
            {t.id for t in benchmarks.training_tasks} if data_mode == "fixed-pool" else set()
        )
        self.task_exposures = {}
        self.benchmarks, self.selector, self.stream = benchmarks, selector, stream
        self.steps_per_block, self.max_steps, self.token_target = (
            steps_per_block,
            max_steps,
            token_target,
        )
        self.protocol = copy.deepcopy(protocol)
        self.event_sink = event_sink or (lambda event: None)
        if deadline is not None and not isinstance(deadline, (int, float)):
            raise ValueError("Deadline must be a Unix epoch timestamp")
        self.deadline = deadline
        self.events = []
        self.cost = dict.fromkeys(self.COST_KEYS, 0)
        self.last_report = None
        self.active = None
        self.started = False
        self.stopped = False
        self.stopped_for_time = False
        self.evaluation_count = 0
        self.evaluation_output_tokens = 0
        self.evaluation_input_tokens = 0
        self.dev_evaluation_count = 0
        self.dev_evaluation_output_tokens = 0
        self.dev_evaluation_input_tokens = 0
        self.dev_reports = {}
        self.dev_report_steps = {}
        self.training_ids = set()
        self.feedback = feedback
        self.paired_split = "feedback" if feedback is not None else "hard_dev"
        self.paired_sha256 = (
            feedback.sha256 if feedback is not None else benchmarks.development_sha256
        )
        self.paired_ids = feedback.ids if feedback is not None else benchmarks.development_ids

    def _dev_evaluator(self, dev_evaluator):
        if dev_evaluator is not None and self.feedback is None:
            raise ValueError("A separate dev evaluator requires a separate feedback set")
        return dev_evaluator

    def compatible(self, report, checkpoint, *, dev=False):
        metadata = report.get("metadata", {})
        return (
            report.get("split") == ("hard_dev" if dev else self.paired_split)
            and report.get("dataset_sha256")
            == (self.benchmarks.development_sha256 if dev else self.paired_sha256)
            and metadata.get("checkpoint_id") == checkpoint["id"]
            and metadata.get("controller_protocol") == self.protocol
        )

    def validate_report(self, report, checkpoint, *, dev=False):
        if not self.compatible(report, checkpoint, dev=dev):
            raise ValueError("Evaluation report checkpoint, dataset or protocol mismatch")
        expected = self.benchmarks.development_ids if dev else self.paired_ids
        if {r["id"] for r in report["results"]} != expected:
            raise ValueError("Evaluation must cover exactly the frozen puzzle ids")
        learning_value(report, report, 1, allowed_splits=(report["split"],))

    def evaluate(self, checkpoint, evaluator, *, dev=False):
        report = evaluator(checkpoint)
        self.validate_report(report, checkpoint, dev=dev)
        if dev:
            self.dev_evaluation_count += 1
            self.dev_evaluation_output_tokens += report["output_tokens"]
            self.dev_evaluation_input_tokens += report["input_tokens"]
        else:
            self.evaluation_count += 1
            self.evaluation_output_tokens += report["output_tokens"]
            self.evaluation_input_tokens += report["input_tokens"]
        return copy.deepcopy(report)

    def start(self, checkpoint, evaluator, cached_report=None, dev_evaluator=None):
        dev_evaluator = self._dev_evaluator(dev_evaluator)
        if self.started:
            raise RuntimeError("Do not restart an evolving controller/solver between blocks")
        if checkpoint["optimizer_step"] != 0:
            raise ValueError("Start a fresh run at step zero; resume is not yet supported")
        self.started = True
        if cached_report is not None and self.compatible(cached_report, checkpoint):
            self.validate_report(cached_report, checkpoint)
            self.last_report = copy.deepcopy(cached_report)
        else:
            self.last_report = self.evaluate(checkpoint, evaluator)
        if dev_evaluator is not None:
            self.dev_reports["baseline"] = self.evaluate(checkpoint, dev_evaluator, dev=True)
            self.dev_report_steps["baseline"] = checkpoint["optimizer_step"]
        self.begin_block(checkpoint)

    def begin_block(self, checkpoint):
        self.validate_report(self.last_report, checkpoint)
        probabilities = self.selector.probabilities()
        config = self.selector.sample()
        self.active = dict(
            index=len(self.events),
            config=config,
            before_checkpoint=copy.deepcopy(checkpoint),
            before_report=copy.deepcopy(self.last_report),
            before_cost=dict(self.cost),
            probabilities_before=probabilities,
            generated_ids=[],
        )

    def training_batch(self, count):
        if self.active is None or self.stopped:
            raise RuntimeError("No active training block")
        tasks = self.stream.batch(self.active["config"], count)
        ids = {task.id for task in tasks}
        if len(tasks) != count or len(ids) != count:
            raise ValueError("Training source must supply the requested number of unique tasks")
        if any(t.config != self.active["config"] for t in tasks):
            raise ValueError("A training block cannot mix configurations")
        if self.data_mode == "fixed-pool":
            if not ids <= self.allowed_training_ids:
                raise ValueError("Fixed-pool training accepts only frozen train IDs")
        elif ids & (self.benchmarks.excluded_ids | self.paired_ids | self.training_ids):
            raise ValueError("Online training must exclude benchmark, feedback and used puzzle IDs")
        self.training_ids.update(ids)
        for task_id in ids:
            self.task_exposures[task_id] = self.task_exposures.get(task_id, 0) + 1
        self.active["generated_ids"].extend(task.id for task in tasks)
        return tasks

    def optimizer_step(self, cost, checkpoint_writer, evaluator, dev_evaluator=None):
        dev_evaluator = self._dev_evaluator(dev_evaluator)
        if self.active is None or self.stopped:
            raise RuntimeError("Unexpected optimizer update outside a training block")
        new_cost = {key: cost[key] for key in self.COST_KEYS}
        if any(type(v) is not int or v < 0 for v in new_cost.values()):
            raise ValueError("Cumulative training costs must be nonnegative integers")
        if new_cost["optimizer_steps"] != self.cost["optimizer_steps"] + 1:
            raise ValueError("Optimizer must continue across blocks without resetting")
        if any(new_cost[k] < self.cost[k] for k in self.COST_KEYS):
            raise ValueError("Cumulative training costs cannot decrease")
        if any(
            new_cost[a] != new_cost[b]
            for a, b in (
                ("sampled_completion_tokens", "optimizer_completion_tokens"),
                ("sampled_prompt_tokens", "optimizer_prompt_tokens"),
                ("sampled_completions", "consumed_completions"),
            )
        ):
            raise ValueError("Consume every rollout before a curriculum optimizer boundary")
        self.cost = new_cost
        steps = self.cost["optimizer_steps"] - self.active["before_cost"]["optimizer_steps"]
        natural_stop = (
            self.cost["sampled_completion_tokens"] >= self.token_target
            or self.cost["optimizer_steps"] >= self.max_steps
        )
        if self.deadline is not None and time.time() >= self.deadline and not natural_stop:
            self.stopped_for_time = True
        self.stopped = natural_stop or self.stopped_for_time
        boundary_reached = (
            self.cost["sampled_completion_tokens"] >= (len(self.events) + 1) * self.tokens_per_block
            if self.tokens_per_block is not None
            else steps >= self.steps_per_block
        )
        if not boundary_reached and not self.stopped:
            return None
        delta = {key: self.cost[key] - self.active["before_cost"][key] for key in self.COST_KEYS}
        if delta["sampled_completions"] != 4 * len(self.active["generated_ids"]):
            raise ValueError("Rollout accounting does not match generated four-sample groups")
        if delta["sampled_completion_tokens"] < 1:
            raise ValueError("Cannot assign learning value to a block without training cost")
        checkpoint = checkpoint_writer()
        if checkpoint["optimizer_step"] != self.cost["optimizer_steps"]:
            raise ValueError("Checkpoint does not identify the completed optimizer step")
        if checkpoint["id"] == self.active["before_checkpoint"]["id"]:
            raise ValueError("Checkpoint identity must include the evolving optimizer step")
        after = self.evaluate(checkpoint, evaluator)
        gain = learning_value(
            self.active["before_report"],
            after,
            delta["sampled_completion_tokens"],
            allowed_splits=(self.paired_split,),
        )
        config = self.active["config"]
        self.selector.update(config, gain["gain"])
        event = dict(
            block=self.active["index"],
            config_key=config.key,
            before_checkpoint=self.active["before_checkpoint"],
            after_checkpoint=checkpoint,
            before_report=self.active["before_report"],
            after_report=after,
            costs=delta,
            cumulative_costs=dict(self.cost),
            learning_value=gain,
            probabilities_before=self.active["probabilities_before"],
            probabilities_after=self.selector.probabilities(),
            config_key_order=[c.key for c in self.selector.configs],
            training_task_ids=self.active["generated_ids"],
            partial_block=not boundary_reached,
            scheduled_token_boundary=(
                (len(self.events) + 1) * self.tokens_per_block
                if self.tokens_per_block is not None
                else None
            ),
            stopped=self.stopped,
            stopped_for_time=self.stopped_for_time,
        )
        self.events.append(event)
        self.event_sink(copy.deepcopy(event))
        self.last_report = after
        self.active = None
        if self.stopped and dev_evaluator is not None:
            self.dev_reports["final"] = self.evaluate(checkpoint, dev_evaluator, dev=True)
            self.dev_report_steps["final"] = checkpoint["optimizer_step"]
        if not self.stopped:
            self.begin_block(checkpoint)
        return event

    def summary(self):
        return dict(
            strategy=self.selector.strategy,
            data_mode=self.data_mode,
            tokens_per_block=self.tokens_per_block,
            task_exposures=dict(self.task_exposures),
            target_completion_tokens=self.token_target,
            max_steps=self.max_steps,
            steps_per_block=self.steps_per_block,
            blocks=len(self.events),
            **self.cost,
            evaluation_count=self.evaluation_count,
            evaluation_output_tokens=self.evaluation_output_tokens,
            evaluation_input_tokens=self.evaluation_input_tokens,
            feedback_set=(
                dict(sha256=self.feedback.sha256, puzzle_count=len(self.feedback.ids))
                if self.feedback is not None
                else None
            ),
            dev_evaluation_count=self.dev_evaluation_count,
            dev_evaluation_output_tokens=self.dev_evaluation_output_tokens,
            dev_evaluation_input_tokens=self.dev_evaluation_input_tokens,
            dev_reports={
                role: dict(
                    checkpoint_id=report["metadata"]["checkpoint_id"],
                    optimizer_step=self.dev_report_steps[role],
                    mean_score=sum(row["score"] for row in report["results"])
                    / len(report["results"]),
                    puzzles=len(report["results"]),
                    input_tokens=report["input_tokens"],
                    output_tokens=report["output_tokens"],
                )
                for role, report in self.dev_reports.items()
            },
            stopped=self.stopped,
            stop_reason=(
                "deadline"
                if self.stopped_for_time
                else "token_target"
                if self.cost["sampled_completion_tokens"] >= self.token_target
                else "max_steps"
                if self.stopped
                else None
            ),
            budget_overshoot_tokens=max(
                0, self.cost["sampled_completion_tokens"] - self.token_target
            ),
            selector_state=self.selector.state_dict(),
            generator_state=self.stream.state_dict(),
            unfinished_block=(
                dict(
                    config_key=self.active["config"].key,
                    before_checkpoint=self.active["before_checkpoint"],
                    training_task_ids=self.active["generated_ids"],
                )
                if self.active is not None
                else None
            ),
        )
