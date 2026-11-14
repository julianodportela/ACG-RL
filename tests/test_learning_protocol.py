import json
from dataclasses import replace

import pytest

from acg_rl.focused_calibration import FOCUS
from acg_rl.learning_protocol import LearningProtocol
from acg_rl.pilot import metrics
from acg_rl.pilot_prompt_check import NativeAnswerProtocol
from acg_rl.protocol import SolverProtocol, protocol_reward
from acg_rl.tasks import Clue, Task, TaskConfig

TASK = Task(FOCUS, (Clue((0, 2), 0, 2),), (2, 0))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<think>x</think><answer>2 0</answer>", 1),
        ("<think>x</think></think><answer>2 0</answer>", 1),
        ("<answer>2 0</answer>", 1),
        ("<think></think><answer>2 0</answer>", 1),
        ("<think><answer>2 0</answer></think>", 0),
        ("<think><answer>2 0</answer>", 0),
        ("<think>x</think><answer>2 0</answer><answer>0 2</answer>", 0),
        ("<think>x</think><answer>0 2</answer><answer>2 0</answer>", 1),
        ("<think>x</think><answer>2 0</answer><think>unfinished", 0),
        ("<think>x</think><answer>3 0</answer>", 0),
        ("<think>x</think><answer>-1 0</answer>", 0),
        ("<think>x</think><answer>2 0 1</answer>", 0),
        ("<think>x</think>\\boxed{2 0}", 0),
        ("<think>x</think><answer>" + "9" * 5000 + " 0</answer>", 0),
    ],
)
def test_outcome_reward_uses_only_the_extracted_final_code(text, expected):
    protocol = LearningProtocol()
    result = protocol.score(text, TASK.answer, TASK.config)
    assert result["reward"] == expected
    for completion in (text, [{"role": "assistant", "content": text}]):
        assert protocol_reward(protocol)([completion], [TASK.answer], [TASK.config.key]) == [
            expected
        ]
    # Extraction must stay identical when only the ground truth changes.
    assert (
        result["parsed_final_code"]
        == protocol.score(text, (1, 1), TASK.config)["parsed_final_code"]
    )


def test_correctness_and_strict_format_are_distinct_metrics():
    protocol = LearningProtocol()
    rows = [
        dict(
            task_id=TASK.id,
            token_limit_hit=False,
            eos_observed=True,
            input_tokens=10,
            output_tokens=20,
            **protocol.score("<answer>2 0</answer>", TASK.answer, TASK.config),
        )
    ]
    assert rows[0]["format_valid"] is False and rows[0]["answer_parseable"] is True
    report = metrics(rows)
    assert report["final_answer_accuracy"] == report["accuracy_given_parseable"] == 1
    assert report["format_valid_rate"] == 0
    assert report["output_code_counts"] == {"2 0": 1}
    assert json.loads(json.dumps(report)) == report


def test_native_prompt_and_version_identity():
    protocol = LearningProtocol()
    assert protocol.prompt(TASK) == NativeAnswerProtocol().prompt(TASK)
    assert "<think>" not in protocol.prompt(TASK) and "</think>" not in protocol.prompt(TASK)
    assert protocol.prompt(TASK) == protocol.prompt(replace(TASK, answer=(99, 99)))
    assert protocol.sha256 != SolverProtocol().sha256
    assert protocol.sha256 != replace(protocol, temperature=0.7).sha256
    with pytest.raises(ValueError):
        LearningProtocol(version="unknown")


def test_screen_v1_protocol_scores_and_prompts_across_configs():
    protocol = LearningProtocol(version="screen-v1")
    config = TaskConfig(length=3, symbols=4, repeats=False, max_clues=6, overlap=0.0)
    task = Task(config, (Clue((0, 1, 2), 1, 1),), (1, 0, 2))
    prompt = protocol.prompt(task)
    assert "exactly three integers" in prompt and "<answer>x y z</answer>" in prompt
    assert "Repeated symbols are not allowed" in prompt
    assert "the three legal integers" in SolverProtocol().prompt(task)
    result = protocol.score("<think>x</think><answer>1 0 2</answer>", task.answer, config)
    assert result["reward"] == 1
    # No-repeat configs reject repeated codes in the scorer too.
    assert protocol.score("<answer>1 1 2</answer>", task.answer, config)["reward"] == 0
    assert protocol.sha256 != LearningProtocol().sha256
