import pytest

from acg_rl.tasks import Task, TaskConfig, feedback, generate, parse_answer, reward, solutions


def test_repeated_symbols_are_not_double_counted():
    assert feedback((1, 1, 2, 3), (1, 2, 1, 1)) == (1, 2)
    assert feedback((0, 0, 0), (0, 1, 1)) == (1, 0)
    assert feedback((0, 1, 2), (2, 0, 1)) == (0, 3)


@pytest.mark.parametrize("repeats", [True, False])
@pytest.mark.parametrize("overlap", [0.0, 0.5])
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_generated_tasks_are_unique_and_deterministic(repeats, overlap, seed):
    config = TaskConfig(length=4, symbols=5, max_clues=10, repeats=repeats, overlap=overlap)
    task = generate(config, seed)
    assert task == generate(config, seed)
    assert solutions(task) == [task.answer]
    assert len(task.clues) <= config.max_clues
    assert all(clue.guess != task.answer for clue in task.clues)
    assert Task.from_dict(task.to_dict()) == task
    assert reward(task, f"Reasoning\n<answer>{' '.join(map(str, task.answer))}</answer>") == 1


@pytest.mark.parametrize(
    "text",
    [
        "0 1 2",
        "<answer>0 1</answer>",
        "<answer>-1 1 2</answer>",
        "<answer>0 1 4</answer>",
        "<answer>0,1,2</answer>",
        "<answer>0 1 2</answer><answer>0 1 2</answer>",
        "<answer>0 1 2</answer></answer>",
        "<answer>0 0 2</answer>",
    ],
)
def test_invalid_answers_fail_closed(text):
    assert parse_answer(text, TaskConfig(repeats=False)) is None


def test_illegal_and_excessive_task_spaces_are_rejected():
    with pytest.raises(ValueError):
        TaskConfig(length=5, symbols=4, repeats=False)
    with pytest.raises(ValueError):
        TaskConfig(length=10, symbols=10)


def test_loading_rejects_a_corrupted_stored_answer():
    task = generate(TaskConfig(), 42)
    row = task.to_dict()
    row["answer"] = [(task.answer[0] + 1) % task.config.symbols, *task.answer[1:]]
    with pytest.raises(ValueError, match="stored answer"):
        Task.from_dict(row)


def test_loading_rejects_an_ambiguous_puzzle():
    row = {"config": {"length": 3, "symbols": 4}, "clues": [], "answer": [0, 1, 2]}
    with pytest.raises(ValueError, match="exactly one solution"):
        Task.from_dict(row)
