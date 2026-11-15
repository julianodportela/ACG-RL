"""CPU checks for the v2 protocol, task space and curriculum selectors (no model imports)."""

import math
import pickle
import random

import pytest

from acg_rl.pilot import reachable_tasks
from acg_rl.pilot_prompt_check import NativeAnswerProtocol
from acg_rl.tasks import Clue, Task, TaskConfig
from acg_rl.v2.curricula import ARMS, make_selector
from acg_rl.v2.protocol import assistant_prefix, score, user_prompt
from acg_rl.v2.space import (
    TaskStream,
    cell_name,
    code_space_size,
    make_eval_set,
    make_grid,
    parse_cell,
)


def test_focus_prompt_is_byte_identical_to_v3_native_prompt():
    tasks = list(reachable_tasks().values())
    assert all(user_prompt(t) == NativeAnswerProtocol().prompt(t) for t in tasks)


def test_general_prompt_and_scorer_follow_the_config():
    config = TaskConfig(length=3, symbols=4, repeats=False, max_clues=12)
    task = Task(config, (Clue((0, 1, 2), 1, 1),), (1, 0, 2))
    prompt = user_prompt(task)
    assert "exactly three integers" in prompt and "<answer>x y z</answer>" in prompt
    assert "Repeated symbols are not allowed in this puzzle." in prompt
    cases = {
        "<think>a</think><answer>1 0 2</answer>": 1.0,
        "<think>a</think></think><answer>1 0 2</answer>": 1.0,
        "<answer>1 0 2</answer>": 1.0,
        "<think><answer>1 0 2</answer>": 0.0,
        "<think>a</think><answer>1 1 2</answer>": 0.0,  # repeats illegal here
        "<think>a</think><answer>1 0 2</answer><answer>2 0 1</answer>": 0.0,  # last tag wins
        "<think>a</think><answer>" + "9" * 5000 + " 0 1</answer>": 0.0,
    }
    for text, expected in cases.items():
        assert score(text, task, True)["reward"] == expected
    assert score("<think>a</think><answer>1 0 2</answer>", task, False)["capped"]


def test_template_opened_thinking_is_scored_as_part_of_the_turn():
    config = TaskConfig(length=3, symbols=4, repeats=False, max_clues=12)
    task = Task(config, (Clue((0, 1, 2), 1, 1),), (1, 0, 2))
    qwen3 = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n"
    qwen35 = qwen3 + "<think>\n"
    assert assistant_prefix(qwen3) == "" and assistant_prefix(qwen35) == "<think>\n"
    unclosed = "trying <answer>1 0 2</answer> maybe"
    closed = "reasoning</think>\n<answer>1 0 2</answer>"
    assert score(assistant_prefix(qwen35) + unclosed, task, True)["reward"] == 0.0
    assert score(assistant_prefix(qwen35) + closed, task, True)["reward"] == 1.0
    assert score(assistant_prefix(qwen3) + closed, task, True)["reward"] == 1.0


def test_grid_names_round_trip_and_drop_tiny_spaces():
    cells = make_grid()
    assert len(cells) == 42
    assert all(parse_cell(cell_name(c)) == c for c in cells)
    assert min(code_space_size(c) for c in cells) == 9


def test_eval_set_is_deterministic_unique_and_excluded_from_training():
    cells = make_grid(lengths=(2,), symbols=(3, 4))
    first, second = make_eval_set(cells, 6, seed=1), make_eval_set(cells, 6, seed=1)
    assert {k: [t.id for t in v] for k, v in first.items()} == {
        k: [t.id for t in v] for k, v in second.items()
    }
    ids = [t.id for tasks in first.values() for t in tasks]
    assert len(ids) == len(set(ids))
    stream = TaskStream(set(ids), seed=3)
    drawn = [stream.next(cells[0]).id for _ in range(50)]
    assert not set(drawn) & set(ids)


def _band_success(config):
    x = (
        math.log2(code_space_size(config))
        - 6.0
        + (0.8 if config.repeats else 0)
        + (0.7 if config.overlap > 0 else 0)
    )
    return 1 / (1 + math.exp(1.2 * x))


def _make(arm, cells, seed):
    extra = {"fixed": {cell_name(c): _band_success(c) for c in cells}} if arm == "static" else {}
    return make_selector(arm, cells, seed=seed, **extra)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_selectors_return_valid_distributions_and_pickle(arm):
    cells = make_grid()
    rng = random.Random(0)
    selector = _make(arm, cells, seed=1)
    for _ in range(30):
        chosen = selector.sample(16)
        selector.update(
            [(c, [float(rng.random() < _band_success(c)) for _ in range(8)]) for c in chosen]
        )
    probs = selector.probs()
    assert abs(sum(probs) - 1) < 1e-9 and min(probs) > 0
    assert all(0 < p < 1 for p in selector.estimates())
    pickle.loads(pickle.dumps(selector.__dict__))


def test_adaptive_selectors_concentrate_on_learnable_cells():
    cells = make_grid()
    rng = random.Random(0)
    signal = {}
    for arm in ARMS:
        selector = _make(arm, cells, seed=2)
        for _ in range(60):
            chosen = selector.sample(16)
            selector.update(
                [(c, [float(rng.random() < _band_success(c)) for _ in range(8)]) for c in chosen]
            )
        probs = selector.probs()
        signal[arm] = sum(
            p * 4 * _band_success(c) * (1 - _band_success(c))
            for p, c in zip(probs, cells, strict=True)
        )
    assert signal["joint"] > signal["factorized"] > signal["uniform"]
    assert signal["joint_lr"] > signal["uniform"] and signal["scalar"] > signal["uniform"]
    assert signal["static"] > signal["factorized"]  # oracle rates on a stationary problem
