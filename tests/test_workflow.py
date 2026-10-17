import json
from dataclasses import replace

import pytest

from acg_rl.data import prepare, read_tasks
from acg_rl.evaluation import evaluate, invalid_solver, learning_value, oracle
from acg_rl.selectors import Selector
from acg_rl.tasks import TaskConfig


@pytest.fixture
def datasets(tmp_path):
    config = {
        "seed": 42,
        "samples_per_config": 2,
        "grid": {
            "length": [3, 4],
            "symbols": [4],
            "max_clues": [8],
            "overlap": [0.0, 0.5],
            "repeats": [True],
        },
        "hard_min_length": 4,
        "ood_holdout": [
            {"length": 4, "symbols": 4, "max_clues": 8, "overlap": 0.5, "repeats": True}
        ],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    out = tmp_path / "data"
    manifest = prepare(config_path, out)
    return config_path, out, manifest


def test_splits_are_disjoint_reproducible_and_hold_out_joint_configs(datasets, tmp_path):
    config, out, manifest = datasets
    second = prepare(config, tmp_path / "second")
    assert manifest == second
    seen = set()
    keys = {}
    for split in manifest["artifacts"]:
        label, tasks = read_tasks(out / f"{split}.jsonl")
        assert split == label
        ids = {task.id for task in tasks}
        assert not seen & ids
        seen |= ids
        keys[split] = {task.config.key for task in tasks}
    assert not keys["train"] & keys["test_ood"]
    assert keys["hard_dev"] <= keys["train"]
    assert keys["test_id"] == keys["train"]
    with pytest.raises(FileExistsError):
        prepare(config, out)


def test_oracle_invalid_control_and_paired_signal(datasets):
    _, out, _ = datasets
    path = out / "hard_dev.jsonl"
    before = evaluate(path, invalid_solver)
    after = evaluate(path, oracle)
    assert before["accuracy"] == 0
    assert after["accuracy"] == 1
    assert after["format_valid_rate"] == 1
    value = learning_value(before, after, training_tokens=2000)
    assert value["gain"] == 1
    assert value["gain_per_1k_training_tokens"] == 0.5
    for forbidden in ("train", "test_id", "test_ood"):
        with pytest.raises(ValueError, match="hard_dev"):
            learning_value({**before, "split": forbidden}, after, 2000)
    with pytest.raises(ValueError, match="frozen dataset"):
        learning_value(before, {**after, "dataset_sha256": "different"}, 2000)
    with pytest.raises(ValueError, match="settings changed"):
        learning_value(before, {**after, "metadata": {"max_new_tokens": 999}}, 2000)


@pytest.mark.parametrize("strategy", ["uniform", "scalar", "independent", "joint"])
def test_selector_probabilities_remain_valid_with_negative_transfer(strategy):
    configs = [TaskConfig(), TaskConfig(length=4)]
    selector = Selector(configs, strategy)
    for _ in range(50):
        selector.update(configs[0], -1)
        selector.update(configs[1], 1)
    probabilities = selector.probabilities()
    assert sum(probabilities) == pytest.approx(1)
    assert all(p >= 0.1 / len(configs) for p in probabilities)
    assert selector.sample() in configs
    if strategy in {"joint", "independent"}:
        assert probabilities[1] > probabilities[0]
    if strategy == "uniform":
        assert probabilities == [0.5, 0.5]


def test_joint_selector_can_represent_an_interaction():
    base = TaskConfig()
    configs = [
        replace(base, length=length, overlap=overlap) for length in [3, 4] for overlap in [0.0, 0.5]
    ]
    joint = Selector(configs, "joint")
    for _ in range(30):
        for config, gain in zip(configs, [1, -1, -1, 1], strict=True):
            joint.update(config, gain)
    probs = joint.probabilities()
    assert probs[0] > probs[1] and probs[3] > probs[2]
    assert joint.state_dict()["strategy"] == "joint"
