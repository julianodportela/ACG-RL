"""Validated optimizer-boundary continuation of the single-GPU static solver pilot."""

import hashlib
import itertools
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from acg_rl.budget import TokenBudget
from acg_rl.data import digest
from acg_rl.pilot import save_json
from acg_rl.protocol import validate_advantages


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tensor_file_digest(path):
    """Hash PEFT tensors in the same name/byte order as the live trainable adapter."""
    payload = path.read_bytes()
    size = int.from_bytes(payload[:8], "little")
    header = json.loads(payload[8 : 8 + size])
    checksum = hashlib.sha256()
    for name in sorted(key for key in header if key != "__metadata__"):
        start, end = header[name]["data_offsets"]
        parameter = name.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        )
        checksum.update(parameter.encode())
        checksum.update(payload[8 + size + start : 8 + size + end])
    return checksum.hexdigest()


@dataclass
class ResumeState:
    checkpoint: Path
    step: int
    identity: dict
    budget: TokenBudget
    rows: list
    parent_plan: dict
    environment: dict
    hashes: dict
    starting_cost: dict

    @property
    def parent(self):
        return self.checkpoint.parent

    def metadata(self):
        return dict(
            parent_run=str(self.parent.resolve()),
            parent_checkpoint=str(self.checkpoint.resolve()),
            parent_git_revision=self.parent_plan["git_revision"],
            start_step=self.step,
            adapter_identity=self.identity,
            source_artifact_sha256=self.hashes,
            inherited_training_cost=self.starting_cost,
        )


def load_resume(checkpoint, protocol, config, data_root, seed, target_steps):
    checkpoint = checkpoint.resolve()
    parent = checkpoint.parent
    required = [
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "cost_state.json",
        "pilot_identity.json",
    ]
    paths = [checkpoint / name for name in required]
    paths += [
        parent / name
        for name in (
            "plan.json",
            "run_config.json",
            "rollouts.jsonl",
            "optimizer_updates.jsonl",
            "cost_journal.jsonl",
            "evaluation_index.json",
            "unchanged_control.json",
        )
    ]
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Resume needs the complete checkpoint and parent run: {path}")
    plan = json.loads((parent / "plan.json").read_text())
    environment = json.loads((parent / "run_config.json").read_text())
    identity = json.loads((checkpoint / "pilot_identity.json").read_text())
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    step = state["global_step"]
    if not 0 < step < target_steps or checkpoint.name != f"checkpoint-{step}":
        raise ValueError("Resume checkpoint step must precede the requested total update count")
    if protocol.version != "solver-pilot-v3" or plan["mode"] != "train":
        raise ValueError("Resume currently supports the static v3 learning pilot")
    expected_identity = dict(
        protocol_sha256=protocol.sha256,
        dataset_manifest_sha256=digest(data_root / "manifest.json"),
        model=config["model"],
        revision=config["revision"],
    )
    for key, value in expected_identity.items():
        if identity.get(key) != value:
            raise ValueError(f"Resume checkpoint identity mismatch: {key}")
    if plan["seed"] != seed:
        raise ValueError("Resume must retain the parent training seed")
    mutable = {
        "experiment",
        "optimizer_updates",
        "max_training_completion_tokens",
        "evaluation_steps",
    }
    if {k: v for k, v in config.items() if k not in mutable} != {
        k: v for k, v in plan["config"].items() if k not in mutable
    }:
        raise ValueError("Resume may change only update/token/time limits and evaluation schedule")
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "manifest.json"):
        path = parent / "inputs" / name
        if digest(path) != digest(data_root / name):
            raise ValueError(f"Resume data mismatch: {name}")
        paths.append(path)
    if (
        tensor_file_digest(checkpoint / "adapter_model.safetensors")
        != identity["adapter_tensor_sha256"]
    ):
        raise ValueError("Saved adapter tensors disagree with the checkpoint identity")
    samples = [row for row in read_rows(parent / "rollouts.jsonl") if row["optimizer_step"] < step]
    budget = TokenBudget(
        json.loads((checkpoint / "cost_state.json").read_text())["target_sampled_completion_tokens"]
    )
    for index in range(step):
        group = [row for row in samples if row["optimizer_step"] == index]
        if len(group) != 16:
            raise ValueError("Resume requires one fully consumed 16-response batch per update")
        if [row["group_id"] for row in group] != [f"{index}:{i // 4}" for i in range(16)]:
            raise ValueError("Resume rollout group sequence changed")
        validate_advantages(group)
        ids = budget.record_generation(group)
        if ids != [row["rollout_id"] for row in group]:
            raise ValueError("Resume rollout identities are not consecutive")
        budget.record_consumption(
            ids, sum(r["input_tokens"] for r in group), sum(r["output_tokens"] for r in group)
        )
        budget.finish_step(index + 1)
    if budget.snapshot() != json.loads((checkpoint / "cost_state.json").read_text()):
        raise ValueError("Checkpoint cost state disagrees with completed rollout history")
    updates = read_rows(parent / "optimizer_updates.jsonl")
    if updates[step - 1]["adapter_tensor_sha256"] != identity["adapter_tensor_sha256"]:
        raise ValueError("Checkpoint adapter differs from the optimizer update journal")
    budget.target = target_steps * 16 * protocol.max_completion_length
    return ResumeState(
        checkpoint,
        step,
        identity,
        budget,
        samples,
        plan,
        environment,
        {str(path.relative_to(parent)): digest(path) for path in paths},
        budget.snapshot(),
    )


def stage_resume(resume, out):
    """Make a continuation self-contained without mutating its parent artifacts."""
    shutil.copytree(resume.checkpoint, out / "resume_checkpoint")
    metadata = out / "resume_parent"
    metadata.mkdir()
    for name in ("plan.json", "run_config.json", "evaluation_index.json"):
        shutil.copyfile(resume.parent / name, metadata / name)
    (out / "rollouts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in resume.rows))
    for name in ("optimizer_updates.jsonl", "cost_journal.jsonl"):
        rows = read_rows(resume.parent / name)
        rows = [row for row in rows if row.get("step", row.get("optimizer_steps")) <= resume.step]
        (out / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    reports = json.loads((resume.parent / "evaluation_index.json").read_text())
    inherited = {}
    for label, report in reports.items():
        if report["checkpoint_step"] > resume.step or report["status"] != "completed":
            continue
        renamed = (
            f"parent-step-{resume.step}{'-no-clues' if label == 'final-no-clues' else ''}"
            if label.startswith("final")
            else label
        )
        shutil.copytree(resume.parent / "eval" / label, out / "eval" / renamed)
        inherited[renamed] = report
    if not {"baseline", "unchanged-control", "baseline-no-clues"} <= inherited.keys():
        raise ValueError("Resume needs the original completed baseline and controls")
    shutil.copyfile(resume.parent / "unchanged_control.json", out / "unchanged_control.json")
    save_json(out / "evaluation_index.json", inherited)
    save_json(out / "resume.json", resume.metadata())
    return inherited


def verify_environment(resume, current):
    for key in ("packages", "sampling", "model", "resolved_revision", "seed", "dtype"):
        if resume.environment[key] != current[key]:
            raise ValueError(f"Resume execution settings changed: {key}")
    keys = (
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "generation_batch_size",
        "steps_per_generation",
        "num_iterations",
        "num_generations",
        "learning_rate",
        "lr_scheduler_type",
        "beta",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "weight_decay",
        "optim",
        "max_grad_norm",
        "loss_type",
        "mask_truncated_completions",
        "seed",
        "data_seed",
        "max_prompt_length",
        "bf16",
        "fp16",
        "ignore_data_skip",
        "shuffle_dataset",
        "dataloader_num_workers",
        "dataloader_drop_last",
    )
    for key in keys:
        if resume.environment["grpo_config"].get(key) != current["grpo_config"].get(key):
            raise ValueError(f"Resume GRPO setting changed: {key}")


def configure_trainer_resume(trainer, resume):
    args = trainer.args
    if args.num_iterations != 1 or args.steps_per_generation != args.gradient_accumulation_steps:
        raise ValueError(
            "Resume requires fully consumed generation batches at each optimizer boundary"
        )
    if args.ignore_data_skip:
        raise ValueError("Resume needs Trainer's saved-step data skipping")
    trainer.rollout_calls = resume.step
    trainer._step = resume.step * args.gradient_accumulation_steps
    trainer._buffered_inputs = None
    # A separate sampler instance preserves the real loader's generator state.
    batch_size = args.per_device_train_batch_size * args.steps_per_generation
    skip = resume.step * args.gradient_accumulation_steps * batch_size
    indices = list(itertools.islice(iter(trainer._get_train_sampler()), skip, skip + batch_size))
    if len(indices) != batch_size:
        raise ValueError(
            "Checkpoint exceeds the first sampler epoch; saved sampler state is required"
        )
    trainer.resume_expected_task_ids = [trainer.train_dataset[int(i)]["task_id"] for i in indices]
    trainer.resume_rng_restored = False
    trainer.resume_batch_verified = False


def verify_restored_trainer(trainer, resume, out):
    from acg_rl.pilot_runtime import adapter_digest

    if (
        trainer.state.global_step != resume.step
        or adapter_digest(trainer.model) != resume.identity["adapter_tensor_sha256"]
    ):
        raise ValueError("Trainer did not restore the requested adapter and optimizer step")
    if not trainer.optimizer.state or any(
        int(value["step"]) != resume.step for value in trainer.optimizer.state.values()
    ):
        raise ValueError("Optimizer moments were not restored at the checkpoint step")
    if trainer.lr_scheduler.last_epoch != resume.step:
        raise ValueError("Scheduler step was not restored")
    save_json(
        out / "resume_restoration.json",
        dict(
            adapter_verified=True,
            optimizer_step=resume.step,
            optimizer_state_entries=len(trainer.optimizer.state),
            scheduler_step=trainer.lr_scheduler.last_epoch,
            grpo_microstep=trainer._step,
            rng_restored=False,
            next_batch_verified=False,
        ),
    )


def mark_rng_restored(trainer, out):
    trainer.resume_rng_restored = True
    report = json.loads((out / "resume_restoration.json").read_text())
    report["rng_restored"] = True
    save_json(out / "resume_restoration.json", report)


def verify_resume_batch(trainer, inputs, out):
    if not trainer.resume_rng_restored:
        raise ValueError("Training generation began before checkpoint RNG restoration")
    if [row["task_id"] for row in inputs] != trainer.resume_expected_task_ids:
        raise ValueError("The resumed data loader did not continue at the expected training batch")
    trainer.resume_batch_verified = True
    report = json.loads((out / "resume_restoration.json").read_text())
    report["next_batch_verified"] = True
    report["first_resumed_task_ids"] = list(dict.fromkeys(row["task_id"] for row in inputs))
    save_json(out / "resume_restoration.json", report)
