"""CPU-only accounting for sampled tokens and safe optimizer-boundary stopping."""

from dataclasses import dataclass, field


def generated_tokens(ids: list[int], eos_token_id: int) -> list[int]:
    """Include the first EOS, exclude padding, and retain every token if capped."""
    try:
        return ids[: ids.index(eos_token_id) + 1]
    except ValueError:
        return list(ids)


@dataclass
class TokenBudget:
    target: int | None = None
    sampled_completion_tokens: int = 0
    sampled_prompt_tokens: int = 0
    optimizer_completion_tokens: int = 0
    optimizer_prompt_tokens: int = 0
    optimizer_steps: int = 0
    generated: dict[int, tuple[int, int]] = field(default_factory=dict)
    consumed: set[int] = field(default_factory=set)

    def __post_init__(self):
        if self.target is not None and (type(self.target) is not int or self.target < 1):
            raise ValueError("Sampled token target must be a positive integer")

    def record_generation(self, rows: list[dict]) -> list[int]:
        """Charge the complete batch before any optimization, regardless of reward."""
        if not rows or len(rows) % 4:
            raise ValueError("Generation must preserve four-completion groups")
        for start in range(0, len(rows), 4):
            group = rows[start : start + 4]
            if len({r["task_id"] for r in group}) != 1:
                raise ValueError("Each group must contain one prompt")
        for row in rows:
            if any(
                type(row[k]) is not int or row[k] < 1 for k in ("input_tokens", "output_tokens")
            ):
                raise ValueError("Token counts must be positive integers")
        sample_ids = []
        for row in rows:
            sample_id = len(self.generated)
            self.generated[sample_id] = (row["input_tokens"], row["output_tokens"])
            self.sampled_prompt_tokens += row["input_tokens"]
            self.sampled_completion_tokens += row["output_tokens"]
            sample_ids.append(sample_id)
        return sample_ids

    def record_consumption(self, sample_ids: list[int], prompt_tokens: int, completion_tokens: int):
        """Track each rollout once; this experiment explicitly uses num_iterations=1."""
        if len(set(sample_ids)) != len(sample_ids) or any(
            i not in self.generated or i in self.consumed for i in sample_ids
        ):
            raise ValueError("Unknown or reused optimizer rollout")
        if prompt_tokens != sum(self.generated[i][0] for i in sample_ids):
            raise ValueError("Optimizer prompt-token accounting mismatch")
        if completion_tokens != sum(self.generated[i][1] for i in sample_ids):
            raise ValueError("Optimizer completion-token accounting mismatch")
        self.consumed.update(sample_ids)
        self.optimizer_prompt_tokens += prompt_tokens
        self.optimizer_completion_tokens += completion_tokens

    @property
    def reached(self) -> bool:
        return self.target is not None and self.sampled_completion_tokens >= self.target

    def finish_step(self, step: int) -> dict:
        if step != self.optimizer_steps + 1:
            raise ValueError("Optimizer boundaries must be consecutive")
        self.optimizer_steps = step
        return self.snapshot()

    def snapshot(self) -> dict:
        return dict(
            target_sampled_completion_tokens=self.target,
            sampled_completion_tokens=self.sampled_completion_tokens,
            sampled_prompt_tokens=self.sampled_prompt_tokens,
            optimizer_completion_tokens=self.optimizer_completion_tokens,
            optimizer_prompt_tokens=self.optimizer_prompt_tokens,
            unused_completion_tokens=self.sampled_completion_tokens
            - self.optimizer_completion_tokens,
            sampled_completions=len(self.generated),
            consumed_completions=len(self.consumed),
            optimizer_steps=self.optimizer_steps,
            target_reached=self.reached,
            budget_overshoot_tokens=(
                max(0, self.sampled_completion_tokens - self.target)
                if self.target is not None
                else 0
            ),
        )

    def final_summary(self) -> dict:
        return {
            **self.snapshot(),
            "stop_reason": "token_target" if self.reached else "max_steps",
            "budget_complete": self.reached if self.target is not None else None,
        }
