"""CPU integration: RNG isolation, phase scheduling and actual ledger separation."""

import importlib.util
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from acg_rl.budget import TokenBudget
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.pilot import prepare_data, save_json
from acg_rl.pilot_runtime import adapter_digest, compare_reports, evaluate_live
from acg_rl.protocol import SolverProtocol

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "solver_pilot_runtime_runner", ROOT / "scripts/run_solver_pilot.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class Tensor:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __getitem__(self, key):
        rows, cols = key
        return Tensor([row[cols] for row in self.rows[rows]])

    def detach(self):
        return self

    cpu = detach

    def tolist(self):
        return self.rows


class Parameter:
    requires_grad = True

    def __init__(self):
        self.value = 0

    def detach(self):
        return self

    contiguous = detach
    cpu = detach
    numpy = detach

    def view(self, dtype):
        return self

    def tobytes(self):
        return bytes([self.value])


class Model:
    training = True
    is_gradient_checkpointing = True

    def __init__(self):
        self.parameter = Parameter()
        self.fail = False

    def named_parameters(self):
        return [("lora_A", self.parameter)]

    def train(self, mode=True):
        self.training = mode

    def eval(self):
        self.train(False)

    def gradient_checkpointing_disable(self):
        self.is_gradient_checkpointing = False

    def gradient_checkpointing_enable(self):
        self.is_gradient_checkpointing = True

    def generate(self, input_ids, generation_config, **kwargs):
        if self.fail:
            raise RuntimeError("simulated GPU failure")
        return Tensor(
            [
                [10] * input_ids.shape[1] + [70, 2]
                for _ in range(generation_config.num_return_sequences)
            ]
        )


class Encoded(dict):
    def to(self, device):
        return self


class Tokenizer:
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is True
        return messages[0]["content"]

    def __call__(self, prompt, **kwargs):
        return Encoded(input_ids=Tensor([[10, 10, 10]]), attention_mask=Tensor([[1, 1, 1]]))

    def decode(self, ids, **kwargs):
        return "<think>Swap.</think><answer>2 0</answer>"

    def save_pretrained(self, folder):
        pass


@pytest.fixture
def runtime(monkeypatch):
    state = {"torch": 11, "cuda": 12, "numpy": 13}
    numpy = SimpleNamespace(
        random=SimpleNamespace(
            get_state=lambda: state["numpy"], set_state=lambda x: state.update(numpy=x)
        )
    )
    torch = SimpleNamespace(
        uint8="byte",
        inference_mode=nullcontext,
        get_rng_state=lambda: state["torch"],
        set_rng_state=lambda x: state.update(torch=x),
        cuda=SimpleNamespace(
            get_rng_state_all=lambda: [state["cuda"]],
            set_rng_state_all=lambda x: state.update(cuda=x[0]),
            max_memory_allocated=lambda: 100,
            max_memory_reserved=lambda: 200,
        ),
    )

    def set_seed(seed):
        random.seed(seed)
        state.update(torch=seed, cuda=seed, numpy=seed)

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "numpy", numpy)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(set_seed=set_seed, TrainerCallback=object)
    )
    return state


def make_trainer(steps=1):
    model = Model()
    return SimpleNamespace(
        model=model,
        accelerator=SimpleNamespace(unwrap_model=lambda m: m, device="cuda"),
        args=SimpleNamespace(max_prompt_length=1024),
        state=SimpleNamespace(global_step=0),
        generation_config=SimpleNamespace(num_return_sequences=1),
        token_budget=TokenBudget(),
    )


@pytest.mark.parametrize("failure", [False, True])
def test_evaluation_restores_rng_model_and_training_ledger(tmp_path, runtime, failure):
    splits, _, _ = prepare_data(tmp_path / "data", SolverProtocol())
    trainer = make_trainer()
    trainer.model.fail = failure
    random.seed(177)
    python_state = random.getstate()
    old = dict(runtime)
    model_hash = adapter_digest(trainer.model)
    if failure:
        with pytest.raises(RuntimeError, match="simulated"):
            evaluate_live(
                trainer, Tokenizer(), SolverProtocol(), splits["dev"][:2], tmp_path / "eval"
            )
    else:
        report = evaluate_live(
            trainer, Tokenizer(), SolverProtocol(), splits["dev"][:2], tmp_path / "eval"
        )
        assert report["metrics"]["completions"] == 4
    assert runtime == old and random.getstate() == python_state
    assert trainer.model.training and trainer.model.is_gradient_checkpointing
    assert adapter_digest(trainer.model) == model_hash
    assert trainer.token_budget.snapshot()["sampled_completions"] == 0


@pytest.mark.parametrize(
    "protocol,preflight,steps",
    [(SolverProtocol(), True, 1), (SolverProtocol(), False, 2), (LearningProtocol(), False, 10)],
)
def test_pilot_phase_schedule_and_update_efficacy(
    tmp_path, runtime, monkeypatch, protocol, preflight, steps
):
    splits, monitor, _ = prepare_data(tmp_path / "data", protocol)
    out = tmp_path / "out"
    out.mkdir()
    args = SimpleNamespace(
        out=out,
        data_root=tmp_path / "data",
        seed=44,
        steps=steps,
        max_seconds=300,
        preflight=preflight,
        prompt_check=False,
        final_test=False,
    )
    evaluation_step = 5 if steps == 10 else 1
    config = dict(model="Qwen/Qwen3-1.7B", revision="pinned", evaluation_steps=[evaluation_step])
    callbacks, draws = [], []
    trainer = make_trainer()
    trainer.optimizer = SimpleNamespace(state={})
    trainer.state.log_history = []
    trainer.add_callback = callbacks.append

    def save_model(folder):
        Path(folder).mkdir(parents=True, exist_ok=True)

    trainer.save_model = save_model
    trainer.save_state = lambda: None

    def train():
        for step in range(1, args.steps + 1):
            draws.append(random.random())
            rows = []
            for i, task in enumerate(splits["train"][:4]):
                for j in range(4):
                    text = (
                        f"<think>x</think><answer>{' '.join(map(str, task.answer))}</answer>"
                        if j < 2
                        else "invalid"
                    )
                    if isinstance(protocol, LearningProtocol):
                        text = text.replace("</think>", "</think></think>")
                    rows.append(
                        dict(
                            group_id=f"{step}:{i}",
                            task_id=task.id,
                            config_key=task.config.key,
                            input_tokens=10,
                            output_tokens=2,
                            completion_ids=[70, 2],
                            token_limit_hit=False,
                            eos_observed=True,
                            text=text,
                            advantage=(0.5 if j < 2 else -0.5) / (math.sqrt(1 / 3) + 1e-4),
                            **protocol.score(text, task.answer, task.config),
                        )
                    )
            with (out / "rollouts.jsonl").open("a") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
            ids = trainer.token_budget.record_generation(rows)
            trainer.token_budget.record_consumption(ids, 160, 32)
            trainer.token_budget.finish_step(step)
            trainer.model.parameter.value += 1
            trainer.optimizer.state[0] = {"step": step}
            trainer.state.global_step = step
            trainer.state.log_history.append(dict(loss=0.1, grad_norm=1.0))
            control = SimpleNamespace(should_save=step == args.steps, should_training_stop=False)
            for callback in callbacks:
                callback.on_step_end(None, trainer.state, control)
            if control.should_save:
                (out / f"checkpoint-{step}").mkdir()
                for callback in callbacks:
                    callback.on_save(None, trainer.state, control)

    trainer.train = train

    def build(training_args, tasks, protocol):
        assert len(tasks) == 252 and training_args.steps == args.steps
        assert training_args.lr_scheduler_type == "constant"
        save_json(out / "run_config.json", dict(resolved_revision="pinned"))
        random.seed(44)
        return trainer, Tokenizer()

    monkeypatch.setattr(runner, "build_trainer", build)
    result = runner.run_gpu(args, config, protocol, splits, monitor, "manifest")
    assert result["status"] == "completed" and result["mechanics_verified"]
    assert result["optimizer_updates"] == args.steps
    assert result["training_cost"]["sampled_completion_tokens"] == 32 * args.steps
    assert result["sampled_evaluation_tokens"] > 0
    assert result["unchanged_control"]["identical_sample_token_ids"]
    assert not any(name.startswith("test") for name in result["evaluations"])
    assert (out / "adapter/pilot_identity.json").exists()
    if preflight:
        assert set(result["evaluations"]) == {"baseline", "unchanged-control", "final"}
        assert "planning_estimate" in result
    else:
        label = f"step-{evaluation_step}"
        assert label in result["evaluations"] and "baseline-no-clues" in result["evaluations"]
        assert result["intermediate_comparisons"][label]["complete"]
        assert (out / f"checkpoint-{evaluation_step}/pilot_identity.json").exists()
        if isinstance(protocol, LearningProtocol):
            assert result["training_diagnostics"]["format_valid_rate"] == 0
            assert result["training_diagnostics"]["final_answer_accuracy"] == 0.5
    expected = random.Random(44)
    assert draws == [expected.random() for _ in range(args.steps)]


def test_comparison_refuses_protocol_or_task_changes():
    first = dict(protocol_sha256="v2", task_ids=["one"], condition="clues", evaluation_seed=144)
    with pytest.raises(ValueError, match="protocol"):
        compare_reports(first, dict(first, protocol_sha256="v3"))


def test_explicit_final_test_loads_only_identified_adapter(tmp_path, runtime, monkeypatch):
    from acg_rl.pilot_runtime import adapter_digest

    protocol = SolverProtocol()
    splits, monitor, _ = prepare_data(tmp_path / "data", protocol)
    out, adapter = tmp_path / "out", tmp_path / "adapter"
    out.mkdir()
    adapter.mkdir()
    args = SimpleNamespace(
        out=out,
        data_root=tmp_path / "data",
        seed=44,
        steps=1,
        max_seconds=300,
        preflight=False,
        prompt_check=False,
        final_test=True,
        adapter=adapter,
    )
    config = dict(model="Qwen/Qwen3-1.7B", revision="pinned", evaluation_steps=[])
    trainer = make_trainer()
    trainer.model.parameter.value = 7
    save_json(
        adapter / "pilot_identity.json",
        runner.identity(
            protocol, "manifest", config["model"], "pinned", adapter_digest(trainer.model)
        ),
    )
    trainer.model.parameter.value = 0

    def build(*args, **kwargs):
        save_json(out / "run_config.json", dict(resolved_revision="pinned"))
        return trainer, Tokenizer()

    def set_weights(model, state):
        model.parameter.value = state["value"]
        return SimpleNamespace(unexpected_keys=[])

    monkeypatch.setattr(runner, "build_trainer", build)
    monkeypatch.setitem(
        sys.modules,
        "peft.utils.save_and_load",
        SimpleNamespace(
            load_peft_weights=lambda *a, **k: {"value": 7}, set_peft_model_state_dict=set_weights
        ),
    )
    result = runner.run_gpu(args, config, protocol, splits, monitor, "manifest")
    assert result["optimizer_updates"] == 0 and result["final_tests_scored"]
    assert set(result["evaluations"]) == {"test-base", "test-adapter"}
    assert result["comparison"]["complete"]
    assert (out / "report.md").exists()
    assert trainer.token_budget.snapshot()["sampled_completions"] == 0


def test_prompt_check_pairs_samples_and_keeps_duplicate_closes_invalid(
    tmp_path, runtime, monkeypatch
):
    protocol = SolverProtocol()
    splits, monitor, _ = prepare_data(tmp_path / "data", protocol)
    out = tmp_path / "out"
    out.mkdir()
    args = SimpleNamespace(out=out, seed=44, steps=1, max_seconds=300, prompt_check=True)
    config = dict(model="Qwen/Qwen3-1.7B", revision="pinned")
    trainer = make_trainer()

    class PromptTokenizer(Tokenizer):
        def __call__(self, prompt, **kwargs):
            texts = prompt if isinstance(prompt, list) else [prompt]
            self.explicit = any("</think>" in text for text in texts)
            return super().__call__(prompt, **kwargs)

        def decode(self, ids, **kwargs):
            close = "</think></think>" if self.explicit else "</think>"
            task = monitor[(len(seeds) - 1) % 4]
            code = " ".join(map(str, task.answer))
            return f"<think>Swap.{close}<answer>{code}</answer>"

    tokenizer = PromptTokenizer()
    seeds = []
    generate = trainer.model.generate

    def capture_seed(*args, **kwargs):
        seeds.append(runtime["torch"])
        return generate(*args, **kwargs)

    def build(*args, **kwargs):
        save_json(out / "run_config.json", dict(resolved_revision="pinned"))
        return trainer, tokenizer

    trainer.model.generate = capture_seed
    monkeypatch.setattr(runner, "build_trainer", build)
    summary = runner.run_gpu(args, config, protocol, splits, monitor, "manifest")
    explicit, native = summary["arms"].values()
    assert seeds[:4] == seeds[4:] and len(set(seeds)) == 4
    assert summary["optimizer_updates"] == 0 and not summary["final_tests_scored"]
    assert explicit["diagnostics"]["strict_correct"] == 0
    assert explicit["diagnostics"]["correct_with_redundant_close"] == 16
    assert native["diagnostics"]["strict_correct"] == 16
    assert native["diagnostics"]["repeated_thinking_closes"] == 0
    assert explicit["report"]["protocol_sha256"] != native["report"]["protocol_sha256"]


def test_continuation_runs_updates_eleven_to_fifty_and_reuses_evaluations(
    tmp_path, runtime, monkeypatch
):
    protocol = LearningProtocol()
    splits, monitor, _ = prepare_data(tmp_path / "data", protocol)
    out = tmp_path / "out"
    out.mkdir()
    (out / "resume_checkpoint").mkdir()
    trainer = make_trainer()
    reports = {}
    for label, tasks, condition in (
        ("baseline", splits["dev"], "clues"),
        ("unchanged-control", monitor, "clues"),
        ("baseline-no-clues", monitor, "no_clues"),
    ):
        reports[label] = evaluate_live(
            trainer, Tokenizer(), protocol, tasks, out / "eval" / label, condition=condition
        )
    save_json(out / "evaluation_index.json", reports)
    trainer.token_budget = TokenBudget(50 * 16 * 8192)
    history = []

    def append_batch(step):
        rows = []
        for i, task in enumerate(splits["train"][(step - 1) * 4 : step * 4]):
            for sample in range(4):
                text = (
                    f"<answer>{' '.join(map(str, task.answer))}</answer>"
                    if sample < 2
                    else "invalid"
                )
                rows.append(
                    dict(
                        group_id=f"{step - 1}:{i}",
                        task_id=task.id,
                        optimizer_step=step - 1,
                        config_key=task.config.key,
                        input_tokens=10,
                        output_tokens=2,
                        token_limit_hit=False,
                        eos_observed=True,
                        advantage=(0.5 if sample < 2 else -0.5) / (math.sqrt(1 / 3) + 1e-4),
                        **protocol.score(text, task.answer, task.config),
                    )
                )
        ids = trainer.token_budget.record_generation(rows)
        with (out / "rollouts.jsonl").open("a") as stream:
            for row, index in zip(rows, ids, strict=True):
                stream.write(json.dumps(dict(row, rollout_id=index)) + "\n")
        trainer.token_budget.record_consumption(ids, 160, 32)
        trainer.token_budget.finish_step(step)
        trainer.model.parameter.value = step

    for step in range(1, 11):
        append_batch(step)
        history.append(
            dict(
                step=step,
                adapter_tensor_sha256=adapter_digest(trainer.model),
                differs_from_previous=True,
            )
        )
    (out / "optimizer_updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
    environment = dict(
        resolved_revision="pinned",
        model="Qwen/Qwen3-1.7B",
        seed=44,
        packages={},
        sampling={},
        dtype="fake",
        grpo_config={},
    )
    resume = SimpleNamespace(
        step=10,
        identity=dict(adapter_tensor_sha256=adapter_digest(trainer.model)),
        environment=environment,
        metadata=lambda: dict(start_step=10),
    )
    args = SimpleNamespace(
        out=out,
        seed=44,
        steps=50,
        max_seconds=300,
        preflight=False,
        prompt_check=False,
        final_test=False,
        resume_state=resume,
    )
    trainer.optimizer = SimpleNamespace(state={0: {"step": 10}})
    trainer.lr_scheduler = SimpleNamespace(last_epoch=10)
    trainer._step = 40
    trainer.state.log_history = []
    callbacks, generated_evaluations = [], []
    trainer.add_callback = callbacks.append
    trainer.save_model = lambda folder: Path(folder).mkdir(parents=True)
    trainer.save_state = lambda: None

    def train(resume_from_checkpoint):
        assert Path(resume_from_checkpoint) == out / "resume_checkpoint"
        trainer.state.global_step = 10
        control = SimpleNamespace(should_save=False, should_training_stop=False)
        for callback in callbacks:
            callback.on_train_begin(None, trainer.state, control)
        for step in range(11, 51):
            append_batch(step)
            trainer.state.global_step = trainer.optimizer.state[0]["step"] = step
            trainer.lr_scheduler.last_epoch = step
            trainer._step += 4
            control = SimpleNamespace(should_save=step == 50, should_training_stop=False)
            for callback in callbacks:
                callback.on_step_end(None, trainer.state, control)
            if control.should_save:
                (out / f"checkpoint-{step}").mkdir()
                for callback in callbacks:
                    callback.on_save(None, trainer.state, control)

    trainer.train = train

    def build(training_args, tasks, protocol, resume):
        assert training_args.steps == 50
        save_json(out / "run_config.json", environment)
        return trainer, Tokenizer()

    def evaluate(*args, **kwargs):
        generated_evaluations.append(args[4].name)
        return evaluate_live(*args, **kwargs)

    monkeypatch.setattr(runner, "build_trainer", build)
    monkeypatch.setattr(runner, "evaluate_live", evaluate)
    summary = runner.run_gpu(
        args,
        dict(environment, revision="pinned", evaluation_steps=[25]),
        protocol,
        splits,
        monitor,
        "manifest",
    )
    assert summary["status"] == "completed"
    assert summary["start_optimizer_step"] == 10 and summary["new_optimizer_updates"] == 40
    assert summary["optimizer_updates"] == 50
    assert summary["training_cost"]["sampled_completions"] == 800
    assert summary["new_training_cost"]["sampled_completion_tokens"] == 40 * 32
    assert summary["sampled_evaluation_tokens"] == 288
    assert summary["inherited_evaluation_tokens"] == 288
    assert generated_evaluations == ["step-25", "final", "final-no-clues"]
    assert (out / "checkpoint-25/pilot_identity.json").exists()
    assert (out / "checkpoint-50/pilot_identity.json").exists()
