"""Live sampled evaluation with isolated RNG and explicit checkpoint identity."""

import copy
import hashlib
import json
import random
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from acg_rl.budget import generated_tokens
from acg_rl.focused_calibration import clue_features
from acg_rl.pilot import metrics, save_json
from acg_rl.tasks import TaskConfig


def adapter_digest(model):
    import torch

    checksum = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if value.requires_grad:
            checksum.update(name.encode())
            checksum.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return checksum.hexdigest()


@contextmanager
def evaluation_scope(model):
    import numpy as np
    import torch

    states = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )
    mode = model.training
    checkpointing = model.is_gradient_checkpointing
    try:
        model.eval()
        if checkpointing:
            model.gradient_checkpointing_disable()
        yield
    finally:
        if checkpointing:
            model.gradient_checkpointing_enable()
        model.train(mode)
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        torch.cuda.set_rng_state_all(states[3])


def task_seed(protocol, task_id, condition):
    key = f"{protocol.evaluation_seed}:{task_id}:{condition}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def batch_seed(protocol, batch_index, condition):
    key = f"{protocol.evaluation_seed}:batch:{batch_index}:{condition}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def evaluate_live(
    trainer,
    tokenizer,
    protocol,
    tasks,
    out,
    *,
    condition="clues",
    deadline=None,
    token_limit=None,
    batch_size=None,
):
    import torch
    from transformers import set_seed

    if out.exists():
        raise FileExistsError("Evaluation outputs are immutable; use a fresh label")
    out.mkdir(parents=True)
    started = time.monotonic()
    model = trainer.accelerator.unwrap_model(trainer.model)
    before = adapter_digest(model)
    generation = copy.deepcopy(trainer.generation_config)
    generation.num_return_sequences = protocol.evaluation_samples
    # The protocol carries the cap; a screened variant may differ from the trainer's.
    generation.max_new_tokens = protocol.max_completion_length
    rows, status, reason = [], "running", None
    initial_step = trainer.state.global_step
    initial_budget = trainer.token_budget.snapshot()

    def save():
        by_structure = defaultdict(list)
        for row in rows:
            by_structure[row["structure_id"]].append(row)
        report = dict(
            status=status,
            stop_reason=reason,
            condition=condition,
            expected_completions=len(tasks) * protocol.evaluation_samples,
            protocol=asdict(protocol),
            protocol_sha256=protocol.sha256,
            checkpoint_step=initial_step,
            checkpoint_adapter_sha256=before,
            task_ids=[t.id for t in tasks],
            evaluation_seed=protocol.evaluation_seed,
            evaluation_batching=(
                f"{batch_size} prompts, {protocol.evaluation_samples} sampled responses each"
                if batch_size
                else f"one prompt, {protocol.evaluation_samples} sampled responses"
            ),
            elapsed_seconds=time.monotonic() - started,
            metrics=metrics(rows),
            per_structure={s: metrics(g) for s, g in sorted(by_structure.items())},
            uncertainty_note="Few held-out structures; descriptive paired differences only. "
            "Responses within a puzzle or symmetry family are correlated.",
        )
        save_json(out / "report.json", report)
        return report

    save()
    padding_side = None
    if batch_size is not None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Evaluation batch size must be a positive integer")
        if tokenizer.pad_token_id is None:
            raise ValueError("Batched evaluation requires a tokenizer pad token")
        padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
    try:
        size = batch_size or 1
        batches = [tasks[index : index + size] for index in range(0, len(tasks), size)]
        with evaluation_scope(model):
            for batch_index, batch in enumerate(batches):
                if deadline is not None and time.monotonic() >= deadline:
                    status, reason = "incomplete", "walltime_limit"
                    return save()
                if token_limit is not None and (
                    sum(r["output_tokens"] for r in rows) >= token_limit
                ):
                    status, reason = "incomplete", "sampled_token_limit"
                    return save()
                prompts = [protocol.render(task, tokenizer, condition) for task in batch]
                encoded = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(trainer.accelerator.device)
                widths = [sum(mask) for mask in encoded["attention_mask"].tolist()]
                if any(length > trainer.args.max_prompt_length for length in widths):
                    raise ValueError("Evaluation prompt would be truncated")
                if batch_size:
                    set_seed(batch_seed(protocol, batch_index, condition))
                else:
                    set_seed(task_seed(protocol, batch[0].id, condition))
                done = len(rows) // protocol.evaluation_samples
                print(
                    f"Evaluation {out.name}: {done + 1}-{done + len(batch)}/{len(tasks)}",
                    flush=True,
                )
                prompt_width = encoded["input_ids"].shape[1]
                with torch.inference_mode():
                    outputs = model.generate(**encoded, generation_config=generation)
                ids = outputs[:, prompt_width:].detach().cpu().tolist()
                if len(ids) != len(batch) * protocol.evaluation_samples:
                    raise ValueError("Evaluation returned an unexpected sample count")
                position = 0
                with (out / "samples.jsonl").open("a") as stream:
                    for task, prompt, input_length in zip(batch, prompts, widths, strict=True):
                        for sample in range(protocol.evaluation_samples):
                            tokens = generated_tokens(ids[position], tokenizer.eos_token_id)
                            position += 1
                            text = tokenizer.decode(tokens, skip_special_tokens=True)
                            row = dict(
                                task_id=task.id,
                                config_key=task.config.key,
                                answer=list(task.answer),
                                sample_index=sample,
                                condition=condition,
                                prompt=prompt,
                                text=text,
                                completion_ids=tokens,
                                input_tokens=input_length,
                                output_tokens=len(tokens),
                                eos_observed=tokenizer.eos_token_id in tokens,
                                token_limit_hit=len(tokens) == protocol.max_completion_length,
                                **clue_features(task),
                                **protocol.score(text, task.answer, task.config),
                            )
                            rows.append(row)
                            stream.write(json.dumps(row) + "\n")
                save()
        status, reason = "completed", "all_planned_samples"
        return save()
    except BaseException as error:
        status, reason = "failed", f"{type(error).__name__}: {error}"
        save()
        raise
    finally:
        if padding_side is not None:
            tokenizer.padding_side = padding_side
        if adapter_digest(model) != before or trainer.state.global_step != initial_step:
            raise RuntimeError("Evaluation modified model weights or optimizer progress")
        if trainer.token_budget.snapshot() != initial_budget:
            raise RuntimeError("Evaluation contaminated the training cost ledger")


def cap_task_scores(directory, tokenizer, caps):
    """Rescore every saved sample as if the completion were cut at each cap.

    Returns {cap: {task_id: mean reward within the cap}} plus the full-cap
    scores under key None. Separates "solves more" from "finishes faster".
    """
    from acg_rl.learning_protocol import LearningProtocol
    from acg_rl.protocol import SolverProtocol

    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    if report["status"] != "completed":
        raise ValueError(f"Cannot rescore an incomplete evaluation: {report['stop_reason']}")
    # Rebuild the class the run actually scored with; solver-pilot-v2 reports
    # carry SolverProtocol fields that LearningProtocol's version gate rejects.
    if report["protocol"]["version"] == "solver-pilot-v2":
        protocol = SolverProtocol(**report["protocol"])
    else:
        protocol = LearningProtocol(**report["protocol"])
    rows = [
        json.loads(line)
        for line in (directory / "samples.jsonl").read_text().splitlines()
        if line.strip()
    ]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row)
    scores = {cap: defaultdict(list) for cap in [*caps, None]}
    for task_id, group in grouped.items():
        for row in group:
            config = TaskConfig(**json.loads(row["config_key"]))
            for cap in caps:
                cut = row["completion_ids"][:cap]
                text = tokenizer.decode(cut, skip_special_tokens=True)
                scores[cap][task_id].append(protocol.score(text, row["answer"], config)["reward"])
            scores[None][task_id].append(row["reward"])
    return {
        cap: {task_id: sum(values) / len(values) for task_id, values in per_task.items()}
        for cap, per_task in scores.items()
    }


def paired_report(report_dir, *, split, dataset_sha256, metadata):
    """Collapse a completed evaluate_live run into one fractional row per puzzle.

    This is the controller-facing paired-feedback shape: `score` is the mean
    protocol reward across that puzzle's sampled responses.
    """
    directory = Path(report_dir)
    report = json.loads((directory / "report.json").read_text())
    if report["status"] != "completed":
        raise ValueError(
            f"Incomplete evaluation cannot feed the controller: {report['stop_reason']}"
        )
    rows = [
        json.loads(line)
        for line in (directory / "samples.jsonl").read_text().splitlines()
        if line.strip()
    ]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row)
    results = [
        dict(
            id=task_id,
            score=sum(row["reward"] for row in group) / len(group),
            samples=len(group),
            correct=sum(row["reward"] for row in group),
            config_key=group[0]["config_key"],
        )
        for task_id, group in sorted(grouped.items())
    ]
    return dict(
        split=split,
        dataset_sha256=dataset_sha256,
        metadata=dict(
            metadata,
            protocol_sha256=report["protocol_sha256"],
            evaluation_seed=report["evaluation_seed"],
            evaluation_batching=report["evaluation_batching"],
        ),
        input_tokens=sum(row["input_tokens"] for row in rows),
        output_tokens=sum(row["output_tokens"] for row in rows),
        results=results,
    )


def compare_reports(before, after):
    for key in ("protocol_sha256", "task_ids", "condition", "evaluation_seed"):
        if before[key] != after[key]:
            raise ValueError(f"Cannot compare mismatched evaluation {key}")
    if before["status"] != "completed" or after["status"] != "completed":
        return dict(complete=False, note="Incomplete evaluations cannot establish a learning gain")
    left = before["metrics"]["per_prompt_accuracy"]
    right = after["metrics"]["per_prompt_accuracy"]
    changes = {k: right[k] - left[k] for k in left}
    structures = {
        k: after["per_structure"][k]["correct_and_valid_rate"]
        - before["per_structure"][k]["correct_and_valid_rate"]
        for k in before["per_structure"]
    }
    return dict(
        complete=True,
        accuracy_change=sum(changes.values()) / len(changes),
        per_puzzle_change=changes,
        per_structure_change=structures,
        note="Diagnostic pilot, not evidence of reproducibility across training seeds",
    )


def unchanged_control(first, repeat, first_rows, repeat_rows):
    if first["checkpoint_adapter_sha256"] != repeat["checkpoint_adapter_sha256"]:
        raise ValueError("No-update control checkpoint identity changed")
    comparison = compare_reports(first, repeat)

    def identities(rows):
        return {(r["task_id"], r["sample_index"]): r["completion_ids"] for r in rows}

    comparison["identical_sample_token_ids"] = identities(first_rows) == identities(repeat_rows)
    comparison["note"] = "No optimizer update between these evaluations; report output variability"
    return comparison
