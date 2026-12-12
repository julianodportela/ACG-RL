"""One persistent GRPO trainer, with configuration decisions at optimizer boundaries."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path

from acg_rl.comparison import MODEL_REVISION
from acg_rl.curriculum import (
    Benchmarks,
    CurriculumController,
    FeedbackSet,
    FixedTrainingPool,
    FreshTaskStream,
    TrainerContinuity,
    preflight_generation,
)
from acg_rl.data import digest, read_tasks
from acg_rl.evaluation import save_report
from acg_rl.learning_protocol import PROTOCOL_VERSIONS, LearningProtocol
from acg_rl.pilot_runtime import evaluate_live, paired_report
from acg_rl.selectors import Selector
from acg_rl.training import (
    add_training_arguments,
    build_trainer,
    rollout_settings,
    summarize_rollouts,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strategy", choices=["uniform", "independent", "joint"], required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--steps-per-block", type=int, default=2)
    parser.add_argument(
        "--tokens-per-block",
        type=int,
        help="Feedback at absolute sampled-token milestones; overrides step cadence",
    )
    parser.add_argument("--data-mode", choices=["fresh", "fixed-pool"], default="fresh")
    parser.add_argument("--generation-seed", type=int, default=1043)
    parser.add_argument("--selector-seed", type=int, default=43)
    parser.add_argument("--protocol-version", choices=PROTOCOL_VERSIONS, default="curriculum-v1")
    parser.add_argument(
        "--feedback-tasks",
        type=Path,
        help="Frozen feedback puzzles for paired gains; dev stays measurement-only",
    )
    parser.add_argument("--evaluation-samples", type=int, default=2)
    parser.add_argument("--evaluation-seed", type=int, default=144)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument(
        "--deadline",
        type=float,
        help="Unix epoch; the run closes cleanly at the next recorded boundary "
        "and exits 3 so a requeueing job can restart it",
    )
    add_training_arguments(parser)
    parser.set_defaults(
        revision=MODEL_REVISION,
        lr_scheduler_type="constant",
        target_completion_tokens=100000,
        seed=43,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_completion_length=8192,
    )
    args = parser.parse_args()
    rollout_settings(args)
    if args.lr_scheduler_type != "constant" or args.revision != MODEL_REVISION:
        parser.error("This controller pilot uses the pinned base and a constant learning rate")
    if args.model != "Qwen/Qwen3-1.7B":
        parser.error("Keep the pinned Qwen3-1.7B model")
    protocol_obj = LearningProtocol(
        version=args.protocol_version,
        evaluation_samples=args.evaluation_samples,
        evaluation_seed=args.evaluation_seed,
        max_completion_length=args.max_completion_length,
    )
    for key in ("temperature", "top_p", "top_k", "max_completion_length"):
        if getattr(args, key) != getattr(protocol_obj, key):
            parser.error(
                f"--{key.replace('_', '-')} must equal the {args.protocol_version} "
                f"protocol value {getattr(protocol_obj, key)}"
            )
    if min(args.steps, args.steps_per_block) < 1 or args.out.exists():
        parser.error("Use positive step counts and a fresh output directory")
    if args.tokens_per_block is not None and args.tokens_per_block < 1:
        parser.error("Use a positive feedback token interval")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("Commit the implementation before a GPU pilot")
    benchmarks = Benchmarks.load(args.benchmarks)
    feedback_set = (
        FeedbackSet.load(args.feedback_tasks, benchmarks) if args.feedback_tasks else None
    )
    manifest = json.loads((args.benchmarks / "manifest.json").read_text())
    args.data = args.benchmarks / manifest["artifacts"]["train"]["file"]
    placeholders = benchmarks.training_tasks
    if len(placeholders) < 4:
        parser.error("Need four loader placeholders; the controller supplies actual training tasks")
    args.out.mkdir(parents=True)
    if args.data_mode == "fresh":
        reserved_ids = feedback_set.ids if feedback_set is not None else None
        preflight = preflight_generation(
            benchmarks, 4 * args.steps, args.generation_seed, reserved_ids=reserved_ids
        )
        stream = FreshTaskStream(benchmarks, args.generation_seed, reserved_ids=reserved_ids)
    else:
        stream = FixedTrainingPool(benchmarks, args.generation_seed)
        preflight = dict(
            passed=True,
            data_mode="fixed-pool",
            train_sha256=digest(args.data),
            configurations={k: len(v) for k, v in stream.tasks.items()},
            reuse_across_batches=True,
            final_tests_scored=False,
        )
    save_report(preflight, args.out / "data_preflight.json")
    if not preflight["passed"]:
        parser.error("Fresh-task preflight failed; inspect data_preflight.json before GPU work")
    import torch
    from transformers import TrainerCallback

    selector = Selector(benchmarks.configs, args.strategy, seed=args.selector_seed)
    holder = {}
    # Loader placeholders are replaced before every real GRPO generation call.
    # The dataset and trainer stay alive across every curriculum block.
    trainer, tokenizer = build_trainer(
        args,
        placeholders[:4],
        task_source=lambda count: holder["controller"].training_batch(count),
        protocol=protocol_obj,
    )
    if getattr(trainer.model.config, "_commit_hash", None) != args.revision:
        raise RuntimeError("Loaded solver base revision mismatch")
    _, development_tasks = read_tasks(benchmarks.development_path)
    feedback_tasks = (
        read_tasks(args.feedback_tasks)[1] if feedback_set is not None else development_tasks
    )
    prompt_ids = [
        tokenizer(protocol_obj.render(task, tokenizer), add_special_tokens=False)["input_ids"]
        for task in development_tasks
    ]
    prompt_hash = hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest()

    def protocol():
        model = trainer.accelerator.unwrap_model(trainer.model)
        return dict(
            base_revision=args.revision,
            dataset_sha256=benchmarks.development_sha256,
            prompt_version=protocol_obj.version,
            protocol_sha256=protocol_obj.sha256,
            prompt_tokenization_sha256=prompt_hash,
            do_sample=True,
            enable_thinking=protocol_obj.enable_thinking,
            temperature=protocol_obj.temperature,
            top_p=protocol_obj.top_p,
            top_k=protocol_obj.top_k,
            evaluation_samples=protocol_obj.evaluation_samples,
            evaluation_seed=protocol_obj.evaluation_seed,
            eval_batch_size=args.eval_batch_size,
            max_new_tokens=protocol_obj.max_completion_length,
            workers=1,
            dtype=str(next(model.parameters()).dtype),
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            attention_implementation=model.config._attn_implementation,
            cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
            flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
            mem_efficient_sdp_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math_sdp_enabled=torch.backends.cuda.math_sdp_enabled(),
            allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            packages={
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "peft", "trl", "accelerate")
            },
        )

    def write_event(event):
        save_report(event, args.out / "blocks" / f"block-{event['block']:04d}.json")
        print(
            json.dumps(
                {
                    "block": event["block"],
                    "config": event["config_key"],
                    "gain": event["learning_value"]["gain"],
                    "sampled_tokens": event["costs"]["sampled_completion_tokens"],
                }
            ),
            flush=True,
        )

    controller = CurriculumController(
        benchmarks,
        selector,
        stream,
        steps_per_block=args.steps_per_block,
        max_steps=args.steps,
        token_target=args.target_completion_tokens,
        protocol=protocol(),
        event_sink=write_event,
        data_mode=args.data_mode,
        tokens_per_block=args.tokens_per_block,
        feedback=feedback_set,
        deadline=args.deadline,
    )
    holder["controller"] = controller

    def checkpoint():
        step = trainer.state.global_step
        path = args.out / "adapters" / f"step-{step:06d}"
        path.mkdir(parents=True, exist_ok=False)
        trainer.save_model(str(path))
        tokenizer.save_pretrained(str(path))
        weight_hash = digest(path / "adapter_model.safetensors")
        state_steps = holder["continuity"].verify(trainer)
        return dict(
            id=f"{args.revision}:{step}:{weight_hash}",
            optimizer_step=step,
            adapter_path=str(path.resolve()),
            adapter_sha256=weight_hash,
            optimizer_state_step_values=state_steps,
        )

    def evaluate_live_set(identity, tasks, split, dataset_sha256, role):
        out_dir = args.out / "evaluations" / f"step-{identity['optimizer_step']:06d}-{role}"
        started = time.monotonic()
        evaluate_live(
            trainer,
            tokenizer,
            protocol_obj,
            tasks,
            out_dir,
            batch_size=args.eval_batch_size,
        )
        report = paired_report(
            out_dir,
            split=split,
            dataset_sha256=dataset_sha256,
            metadata=dict(
                backend="hf-live",
                do_sample=True,
                enable_thinking=protocol_obj.enable_thinking,
                seed=protocol_obj.evaluation_seed,
                max_new_tokens=protocol_obj.max_completion_length,
                prompt_version=protocol_obj.version,
                cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
                checkpoint_id=identity["id"],
                checkpoint=identity,
                controller_protocol=protocol(),
                job_id=os.environ.get("SLURM_JOB_ID"),
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        save_report(report, out_dir / "paired.json")
        return report

    def evaluate_paired(identity):
        if feedback_set is not None:
            return evaluate_live_set(
                identity, feedback_tasks, "feedback", feedback_set.sha256, "feedback"
            )
        return evaluate_live_set(
            identity,
            development_tasks,
            "hard_dev",
            benchmarks.development_sha256,
            "dev",
        )

    def evaluate_dev(identity):
        return evaluate_live_set(
            identity,
            development_tasks,
            "hard_dev",
            benchmarks.development_sha256,
            "dev",
        )

    class CurriculumCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            holder["continuity"] = TrainerContinuity(trainer)
            controller.start(
                checkpoint(),
                evaluate_paired,
                dev_evaluator=evaluate_dev if feedback_set is not None else None,
            )

        def on_step_end(self, args, state, control, **kwargs):
            holder["continuity"].verify(trainer)
            event = controller.optimizer_step(
                trainer.token_budget.snapshot(),
                checkpoint,
                evaluate_paired,
                dev_evaluator=evaluate_dev if feedback_set is not None else None,
            )
            if event is not None:
                control.should_save = True
            if controller.stopped:
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kwargs):
            path = (
                Path(args.output_dir) / f"checkpoint-{state.global_step}" / "curriculum_state.json"
            )
            path.write_text(json.dumps(controller.summary(), indent=2) + "\n")

    trainer.add_callback(CurriculumCallback())
    save_report(
        dict(
            strategy=args.strategy,
            data_mode=args.data_mode,
            tokens_per_block=args.tokens_per_block,
            selector_initial_state=selector.state_dict(),
            selector_implementation_sha256=digest(Path("src/acg_rl/selectors.py")),
            steps_per_block=args.steps_per_block,
            max_steps=args.steps,
            target_completion_tokens=args.target_completion_tokens,
            selector_seed=args.selector_seed,
            generation_seed=args.generation_seed,
            manifest_sha256=benchmarks.manifest_sha256,
            protocol=controller.protocol,
            protocol_version=protocol_obj.version,
            protocol_sha256=protocol_obj.sha256,
            feedback_sha256=feedback_set.sha256 if feedback_set is not None else None,
            feedback_tasks=str(args.feedback_tasks) if args.feedback_tasks else None,
            paired_split=controller.paired_split,
            resume_supported=False,
        ),
        args.out / "curriculum_config.json",
    )
    status, failure = "failed", None
    try:
        trainer.train()  # Exactly one call: Adam moments and scheduler never reset at a block.
        trainer.save_state()
        if not controller.stopped or controller.active is not None:
            raise RuntimeError("Trainer stopped before completing the controller protocol")
        status = "stopped_for_time" if controller.stopped_for_time else "completed"
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_report(
            {**controller.summary(), "status": status, "failure": failure},
            args.out / "curriculum_summary.json",
        )
    rows = [json.loads(line) for line in (args.out / "rollouts.jsonl").read_text().splitlines()]
    save_report(summarize_rollouts(rows), args.out / "rollout_summary.json")
    if controller.stopped_for_time:
        # Exit 3: the job wrapper requeues and restarts this arm from scratch
        # (curriculum runs do not support mid-run resume yet).
        raise SystemExit(3)


if __name__ == "__main__":
    main()
