import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from acg_rl.focused_calibration import FOCUS
from acg_rl.protocol import SolverProtocol, protocol_reward, validate_advantages
from acg_rl.tasks import Clue, Task
from acg_rl.training import training_examples

TASK = Task(FOCUS, (Clue((0, 2), 0, 2),), (2, 0))


@pytest.mark.parametrize(
    "text,score",
    [
        ("<think>Swap.</think><answer>2 0</answer>", 1),
        ("<think>Swap.</think>Answer: <answer>2 0</answer> done", 1),
        ("<think>Example <answer>1 2</answer>.</think><answer>2 0</answer>", 1),
        ("<think>Swap.</think><answer>0 2</answer>", 0),
        ("<think>Answer <answer>2 0</answer>.</think>\\boxed{2 0}", 0),
        ("<think>Answer <answer>2 0</answer>", 0),
        ("<answer>2 0</answer>", 0),
        ("</think><think>x<answer>2 0</answer>", 0),
        ("<think>x</think><think>y</think><answer>2 0</answer>", 0),
        ("<think>x</think><answer>2 0</answer><answer>2 0</answer>", 0),
        ("<think>x</think><answer>3 0</answer>", 0),
        ("<think>x</think><answer>-1 0</answer>", 0),
        ("<think>x</think><answer>2 0 1</answer>", 0),
        ("<think>x</think><answer>x y</answer>", 0),
        ("<think> </think><answer>2 0</answer>", 0),
    ],
)
def test_final_answer_contract_and_reward_parity(text, score):
    protocol = SolverProtocol()
    diagnostic = protocol.score(text, TASK.answer, TASK.config)
    assert diagnostic["reward"] == score
    reward = protocol_reward(protocol)
    for completion in (text, [{"role": "assistant", "content": text}]):
        assert reward([completion], [TASK.answer], [TASK.config.key]) == [score]
    assert (
        diagnostic["answer_correct"] is None
        if not diagnostic["format_valid"]
        else isinstance(diagnostic["answer_correct"], bool)
    )


def test_illegal_large_integer_does_not_crash_reward():
    text = "<think>x</think><answer>" + "9" * 5000 + " 0</answer>"
    assert SolverProtocol().score(text, TASK.answer, TASK.config)["reward"] == 0


def test_protocol_identity_and_prompt_are_not_answer_dependent():
    protocol = SolverProtocol()
    assert protocol.sha256 != replace(protocol, temperature=0.7).sha256
    for condition in ("clues", "no_clues"):
        assert protocol.prompt(TASK, condition) == protocol.prompt(
            replace(TASK, answer=(99, 99)), condition
        )
    assert "-> exact=" not in protocol.prompt(TASK, "no_clues")
    with pytest.raises(ValueError):
        SolverProtocol(version="old")


def test_training_renderer_enables_native_thinking_only_for_explicit_protocol():
    observed = []

    def template(messages, **kwargs):
        observed.append(kwargs["enable_thinking"])
        return messages[0]["content"]

    tokenizer = SimpleNamespace(apply_chat_template=template)
    legacy = training_examples([TASK], tokenizer)
    modern = training_examples([TASK], tokenizer, SolverProtocol())
    assert observed == [False, True]
    assert legacy[0]["prompt"] == TASK.prompt()
    assert modern[0]["prompt"] == SolverProtocol().prompt(TASK)
    assert modern[0]["task_id"] == legacy[0]["task_id"]


def test_actual_advantages_are_checked_against_new_rewards():
    rows = [dict(task_id="x", reward=1, advantage=0) for _ in range(4)]
    validate_advantages(rows)
    rows[0]["advantage"] = float("nan")
    with pytest.raises(ValueError, match="advantage"):
        validate_advantages(rows)
    with pytest.raises(ValueError, match="four-response"):
        validate_advantages(rows[:3])


def test_raw_archived_thinking_failures_are_covered_by_contract():
    # A repeated example is harmless inside reasoning; a guess there is never a submission.
    protocol = SolverProtocol()
    first = "<think><answer>2 0</answer></think>Final: 2 0"
    second = "<think>Try <answer>0 2</answer></think><answer>2 0</answer>"
    assert protocol.score(first, TASK.answer, TASK.config)["reward"] == 0
    assert protocol.score(second, TASK.answer, TASK.config)["reward"] == 1
    assert json.loads(json.dumps(protocol.score(second, TASK.answer, TASK.config)))[
        "parsed_final_code"
    ] == [2, 0]
