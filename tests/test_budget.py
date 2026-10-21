import pytest

from acg_rl.budget import TokenBudget, generated_tokens


def group(lengths=(3, 4, 5, 6)):
    return [
        {
            "task_id": "puzzle",
            "input_tokens": 10,
            "output_tokens": length,
            "reward": 0,
            "format_valid": False,
            "token_limit_hit": True,
        }
        for length in lengths
    ]


def test_counts_eos_and_full_capped_sequence_without_charging_padding():
    assert generated_tokens([7, 8, 2, 2, 2], 2) == [7, 8, 2]
    assert generated_tokens([7, 8, 9], 2) == [7, 8, 9]
    assert generated_tokens([2, 0, 0], 2) == [2]


def test_target_is_charged_at_generation_but_stop_is_at_optimizer_boundary():
    budget = TokenBudget(10)
    ids = budget.record_generation(group())
    assert budget.reached
    assert budget.optimizer_steps == 0
    # TRL shuffles the generation batch before slicing it into microbatches.
    budget.record_consumption([ids[2], ids[0]], 20, 8)
    assert budget.snapshot()["unused_completion_tokens"] == 10
    budget.record_consumption([ids[3], ids[1]], 20, 10)
    record = budget.finish_step(1)
    assert record["budget_overshoot_tokens"] == 8
    assert record["unused_completion_tokens"] == 0
    assert record["sampled_completions"] == 4
    assert budget.final_summary()["stop_reason"] == "token_target"


def test_unused_generated_samples_are_charged_and_step_limit_is_incomplete():
    budget = TokenBudget(100)
    ids = budget.record_generation(group())
    budget.record_consumption(ids[:2], 20, 7)
    budget.finish_step(1)
    summary = budget.final_summary()
    assert summary["sampled_completion_tokens"] == 18
    assert summary["optimizer_completion_tokens"] == 7
    assert summary["unused_completion_tokens"] == 11
    assert summary["stop_reason"] == "max_steps"
    assert summary["budget_complete"] is False


def test_no_target_preserves_fixed_step_runs():
    budget = TokenBudget()
    budget.record_generation(group())
    assert not budget.reached
    assert budget.final_summary()["budget_complete"] is None


def test_group_validation_is_atomic_and_reuse_is_rejected():
    budget = TokenBudget(10)
    with pytest.raises(ValueError, match="four-completion"):
        budget.record_generation(group()[:3])
    rows = group()
    rows[1]["task_id"] = "other"
    with pytest.raises(ValueError, match="one prompt"):
        budget.record_generation(rows)
    assert budget.sampled_completion_tokens == 0
    ids = budget.record_generation(group())
    with pytest.raises(ValueError, match="completion-token"):
        budget.record_consumption(ids, 40, 17)
    assert not budget.consumed
    budget.record_consumption(ids, 40, 18)
    with pytest.raises(ValueError, match="reused"):
        budget.record_consumption(ids, 40, 18)
    with pytest.raises(ValueError, match="consecutive"):
        budget.finish_step(2)


@pytest.mark.parametrize("target", [0, -1, 2.5, True])
def test_invalid_targets_fail(target):
    with pytest.raises(ValueError):
        TokenBudget(target)
