import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from acg_rl.budget import TokenBudget
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.pilot import prepare_data, save_json
from acg_rl.pilot_resume import load_resume, stage_resume, tensor_file_digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def saved_run(tmp_path):
    protocol = LearningProtocol()
    data, parent = tmp_path / "data", tmp_path / "parent"
    splits, _, _ = prepare_data(data, protocol)
    parent.mkdir()
    shutil.copytree(data, parent / "inputs")
    config = json.loads((ROOT / "configs/solver-pilot-v3.json").read_text())
    checkpoint = parent / "checkpoint-2"
    checkpoint.mkdir()
    tensor_header = json.dumps(
        {"base.lora_A.weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
    ).encode()
    (checkpoint / "adapter_model.safetensors").write_bytes(
        len(tensor_header).to_bytes(8, "little") + tensor_header + b"x"
    )
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (checkpoint / name).write_bytes(b"not loaded by CPU validation")
    save_json(checkpoint / "adapter_config.json", {})
    save_json(checkpoint / "trainer_state.json", dict(global_step=2))
    from acg_rl.data import digest

    identity = dict(
        protocol_sha256=protocol.sha256,
        dataset_manifest_sha256=digest(data / "manifest.json"),
        model=config["model"],
        revision=config["revision"],
        adapter_tensor_sha256=tensor_file_digest(checkpoint / "adapter_model.safetensors"),
    )
    save_json(checkpoint / "pilot_identity.json", identity)
    save_json(
        parent / "plan.json", dict(config=config, seed=44, mode="train", git_revision="fixture")
    )
    save_json(parent / "run_config.json", {})
    samples, updates, costs = [], [], []
    budget = TokenBudget(config["max_training_completion_tokens"])
    for step in range(2):
        batch = []
        for i, task in enumerate(splits["train"][step * 4 : step * 4 + 4]):
            for _sample in range(4):
                text = f"<answer>{' '.join(map(str, task.answer))}</answer>"
                row = dict(
                    group_id=f"{step}:{i}",
                    task_id=task.id,
                    optimizer_step=step,
                    input_tokens=10,
                    output_tokens=2,
                    advantage=0,
                    **protocol.score(text, task.answer, task.config),
                )
                batch.append(row)
        ids = budget.record_generation(batch)
        samples.extend(dict(row, rollout_id=index) for row, index in zip(batch, ids, strict=True))
        budget.record_consumption(ids, 160, 32)
        costs.append(budget.finish_step(step + 1))
        updates.append(dict(step=step + 1, adapter_tensor_sha256=identity["adapter_tensor_sha256"]))
    for name, rows in (
        ("rollouts.jsonl", samples),
        ("optimizer_updates.jsonl", updates),
        ("cost_journal.jsonl", costs),
    ):
        (parent / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    save_json(checkpoint / "cost_state.json", budget.snapshot())
    reports = {}
    for label in ("baseline", "unchanged-control", "baseline-no-clues", "final", "final-no-clues"):
        report = dict(status="completed", checkpoint_step=2 if label.startswith("final") else 0)
        folder = parent / "eval" / label
        folder.mkdir(parents=True)
        save_json(folder / "report.json", report)
        (folder / "samples.jsonl").write_text("")
        reports[label] = report
    save_json(parent / "evaluation_index.json", reports)
    save_json(parent / "unchanged_control.json", dict(identical_sample_token_ids=True))
    extended = dict(
        config,
        optimizer_updates=50,
        max_training_completion_tokens=50 * 16 * 8192,
        evaluation_steps=[25],
    )
    return checkpoint, protocol, extended, data


def test_resume_validates_costs_and_stages_a_self_contained_parent(saved_run, tmp_path):
    checkpoint, protocol, config, data = saved_run
    resume = load_resume(checkpoint, protocol, config, data, 44, 50)
    assert resume.step == resume.budget.optimizer_steps == 2
    assert resume.budget.target == 50 * 16 * 8192
    assert len(resume.budget.generated) == len(resume.budget.consumed) == 32
    out = tmp_path / "continuation"
    out.mkdir()
    reports = stage_resume(resume, out)
    assert "parent-step-2" in reports and "parent-step-2-no-clues" in reports
    assert (out / "resume_checkpoint/optimizer.pt").read_bytes() == (
        checkpoint / "optimizer.pt"
    ).read_bytes()
    resume.budget.optimizer_steps = 3
    assert resume.metadata()["inherited_training_cost"]["optimizer_steps"] == 2
    assert json.loads((checkpoint / "trainer_state.json").read_text())["global_step"] == 2


@pytest.mark.parametrize("corruption", ["seed", "adapter", "rng", "cost", "data", "protocol"])
def test_resume_rejects_incompatible_or_incomplete_checkpoints(saved_run, corruption):
    checkpoint, protocol, config, data = saved_run
    seed = 45 if corruption == "seed" else 44
    if corruption == "adapter":
        path = checkpoint / "adapter_model.safetensors"
        path.write_bytes(path.read_bytes()[:-1] + b"z")
    elif corruption == "rng":
        (checkpoint / "rng_state.pth").unlink()
    elif corruption == "cost":
        value = json.loads((checkpoint / "cost_state.json").read_text())
        save_json(checkpoint / "cost_state.json", dict(value, sampled_completion_tokens=9999))
    elif corruption == "data":
        with (checkpoint.parent / "inputs/train.jsonl").open("a") as stream:
            stream.write("\n")
    elif corruption == "protocol":
        config = dict(config, protocol=dict(config["protocol"], temperature=0.7))
    with pytest.raises(ValueError):
        load_resume(checkpoint, protocol, config, data, seed, 50)


def test_real_grpo_resume_matches_uninterrupted_optimizer_rng_and_next_batches(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    import numpy as np
    from datasets import Dataset
    from peft import LoraConfig
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        PreTrainedTokenizerFast,
        TrainerCallback,
        set_seed,
    )
    from trl import GRPOConfig, GRPOTrainer

    from acg_rl.pilot_resume import (
        configure_trainer_resume,
        mark_rng_restored,
        verify_restored_trainer,
        verify_resume_batch,
    )
    from acg_rl.pilot_runtime import adapter_digest

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, **{f"p{i}": i + 3 for i in range(64)}}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        eos_token="[EOS]",
        bos_token="[EOS]",
        unk_token="[UNK]",
    )
    dataset = Dataset.from_list([dict(prompt=f"p{i}", task_id=str(i)) for i in range(64)])

    def reward(completions, **kwargs):
        return [float(sum(map(ord, completion)) % 2) for completion in completions]

    def create(folder, steps, resume=None):
        set_seed(44)
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(vocab),
                n_layer=1,
                n_head=1,
                n_embd=8,
                n_positions=32,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                resid_pdrop=0,
                embd_pdrop=0,
                attn_pdrop=0,
            )
        )
        seen = []

        class TrackedGRPO(GRPOTrainer):
            def _load_rng_state(self, path):
                super()._load_rng_state(path)
                if resume:
                    mark_rng_restored(self, folder)

            def _generate_and_score_completions(self, inputs):
                if resume and not self.resume_batch_verified:
                    verify_resume_batch(self, inputs, folder)
                rng = torch.get_rng_state().clone()
                python_rng, numpy_rng = random.getstate(), np.random.get_state()
                result = super()._generate_and_score_completions(inputs)
                seen.append(
                    (
                        self.state.global_step,
                        [r["task_id"] for r in inputs],
                        result["completion_ids"].clone(),
                        rng,
                        python_rng,
                        numpy_rng,
                    )
                )
                return result

        class RestoreCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                if resume:
                    verify_restored_trainer(trainer, resume, folder)

        config = GRPOConfig(
            output_dir=str(folder),
            use_cpu=True,
            bf16=False,
            fp16=False,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            generation_batch_size=16,
            num_generations=4,
            num_iterations=1,
            max_prompt_length=8,
            max_completion_length=4,
            max_steps=steps,
            learning_rate=0.001,
            lr_scheduler_type="constant",
            seed=44,
            data_seed=44,
            save_steps=2,
            logging_steps=1,
            report_to="none",
            disable_tqdm=True,
            remove_unused_columns=False,
            optim="adamw_torch",
            beta=0.04,
        )
        trainer = TrackedGRPO(
            model=model,
            args=config,
            processing_class=tokenizer,
            train_dataset=dataset,
            reward_funcs=reward,
            peft_config=LoraConfig(
                r=2, lora_alpha=4, target_modules=["c_attn"], task_type="CAUSAL_LM"
            ),
            callbacks=[RestoreCallback()],
        )
        if resume:
            configure_trainer_resume(trainer, resume)
        return trainer, seen

    try:
        full, full_seen = create(tmp_path / "full", 4)
        full.train()
        first, _ = create(tmp_path / "first", 2)
        first.train()
        resume = SimpleNamespace(
            step=2, identity=dict(adapter_tensor_sha256=adapter_digest(first.model))
        )
        continuation, continued_seen = create(tmp_path / "continued", 4, resume)
        continuation.train(resume_from_checkpoint=str(tmp_path / "first/checkpoint-2"))
        assert continuation.state.global_step == continuation.lr_scheduler.last_epoch == 4
        assert full._step == continuation._step == 16
        assert adapter_digest(full.model) == adapter_digest(continuation.model)
        assert len(continued_seen) == 2
        for expected, actual in zip(full_seen[2:], continued_seen, strict=True):
            assert expected[:2] == actual[:2]
            assert torch.equal(expected[2], actual[2]) and torch.equal(expected[3], actual[3])
            assert expected[4] == actual[4]
            assert expected[5][0] == actual[5][0] and expected[5][2:] == actual[5][2:]
            assert np.array_equal(expected[5][1], actual[5][1])
        for before, after in zip(
            full.optimizer.state.values(), continuation.optimizer.state.values(), strict=True
        ):
            assert before.keys() == after.keys()
            for key in before:
                assert torch.equal(before[key], after[key])
        restoration = json.loads((tmp_path / "continued/resume_restoration.json").read_text())
        assert restoration["rng_restored"] and restoration["next_batch_verified"]
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

        evaluator, _ = create(tmp_path / "evaluator", 4)
        loaded = set_peft_model_state_dict(
            evaluator.model, load_peft_weights(str(tmp_path / "full/checkpoint-4"), device="cpu")
        )
        assert not loaded.unexpected_keys
        assert adapter_digest(evaluator.model) == adapter_digest(full.model)
        assert evaluator.state.global_step == 0 and evaluator.optimizer is None
    finally:
        torch.set_num_threads(original_threads)
