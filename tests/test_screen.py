"""CPU checks for the multi-configuration screen's grid, prep and taxonomy."""

import pytest

from acg_rl.focused_calibration import clue_features
from acg_rl.screen import (
    cell_slug,
    group_kind,
    outcome,
    prepare_cells,
    screen_cells,
    summarize_cell,
    summarize_screen,
)
from acg_rl.tasks import Clue, Task, TaskConfig, code_space, solutions


def test_grid_is_the_proposed_eight_cells():
    cells = screen_cells()
    assert len(cells) == 8
    assert all(c.max_clues == 6 and c.overlap == 0.0 for c in cells)
    sizes = {len(code_space(c.length, c.symbols, c.repeats)) for c in cells}
    assert sizes == {6, 9, 12, 16, 24, 27, 64}
    assert len({c.key for c in cells}) == 8


def test_cell_slug_distinguishes_repetition():
    config = TaskConfig(length=2, symbols=3, repeats=True, max_clues=6, overlap=0.0)
    variant = TaskConfig(length=2, symbols=3, repeats=False, max_clues=6, overlap=0.0)
    assert cell_slug(config) == "l2-s3-rep"
    assert cell_slug(variant) == "l2-s3-norep"


def test_prepare_cells_is_deterministic_and_solvable():
    cells = prepare_cells(screen_cells(), per_cell=4, seed=70142)
    assert set(cells) == {c.key for c in screen_cells()}
    for tasks in cells.values():
        assert len(tasks) == 4
        assert len({t.id for t in tasks}) == 4
        for task in tasks:
            assert solutions(task) == [task.answer]
    repeat = prepare_cells(screen_cells(), per_cell=4, seed=70142)
    assert {key: [t.id for t in tasks] for key, tasks in cells.items()} == {
        key: [t.id for t in tasks] for key, tasks in repeat.items()
    }


def test_prepare_cells_rejects_bad_counts():
    with pytest.raises(ValueError):
        prepare_cells(screen_cells(), per_cell=0)


def task(clues=None):
    config = TaskConfig(length=2, symbols=3, repeats=True, max_clues=6)
    clues = clues if clues is not None else (Clue((0, 1), 0, 1), Clue((2, 2), 0, 0))
    return Task(config, clues, (1, 0))


def row(task, reward, *, parseable=None, capped=False, tokens=100):
    valid = reward or (parseable if parseable is not None else False)
    return dict(
        task_id=task.id,
        reward=float(reward),
        format_valid=valid,
        answer_parseable=valid,
        thinking_closed=True,
        token_limit_hit=capped,
        eos_observed=not capped,
        output_tokens=tokens,
        input_tokens=200,
        parsed_final_code=[1, 0] if valid else None,
    )


def test_outcome_taxonomy_distinguishes_wrong_capped_invalid():
    t = task()
    assert outcome(row(t, 1)) == "correct"
    assert outcome(row(t, 0, parseable=True)) == "valid_wrong"
    assert outcome(row(t, 0, parseable=False, capped=True)) == "capped"
    assert outcome(row(t, 0, parseable=False)) == "invalid"


def test_group_kind_separates_correctness_gradient_from_truncation():
    t = task()
    correct = row(t, 1)
    wrong = row(t, 0, parseable=True)
    capped = row(t, 0, parseable=False, capped=True)
    invalid = row(t, 0, parseable=False)
    assert group_kind([correct] * 4) == "all_correct"
    assert group_kind([correct, correct, wrong, capped]) == "correct_vs_valid_wrong"
    assert group_kind([correct, correct, capped, invalid]) == "correct_vs_capped_or_invalid"
    assert group_kind([wrong, wrong, wrong, capped]) == "valid_wrong_only"
    assert group_kind([capped, capped, invalid, invalid]) == "capped_or_invalid_only"


def test_summarize_cell_counts_group_kinds_and_clues():
    t1 = task()
    t2 = task((Clue((1, 2), 1, 0), Clue((0, 0), 0, 0)))
    rows = [
        row(t1, 1),
        row(t1, 1),
        row(t1, 0, parseable=True),
        row(t1, 0, parseable=False, capped=True),
        row(t2, 0, parseable=False, capped=True),
        row(t2, 0, parseable=False, capped=True),
        row(t2, 0, parseable=False, capped=True),
        row(t2, 0, parseable=False),
    ]
    summary = summarize_cell(rows, [t1, t2])
    assert summary["completions"] == 8
    assert summary["correct_and_valid_rate"] == 0.25
    assert summary["group_kinds"]["correct_vs_valid_wrong"] == 1
    assert summary["group_kinds"]["capped_or_invalid_only"] == 1
    assert summary["informative_group_rate"] == 0.5
    assert summary["realized_clue_counts"] == {2: 2}
    assert summary["structure_count"] == len({clue_features(t)["structure_id"] for t in (t1, t2)})


def test_summarize_screen_aggregates_caps_and_cells():
    t = task()
    rows = [row(t, 1), row(t, 0, parseable=True), row(t, 0), row(t, 0)]
    evaluations = {
        (8192, t.config.key): dict(tasks=[t], rows=rows),
        (4096, t.config.key): dict(tasks=[t], rows=rows),
    }
    screen = summarize_screen(evaluations)
    assert screen["caps"] == [4096, 8192]
    assert set(screen["cells"]) == {"4096", "8192"}
    assert screen["completions"] == 8
    assert screen["sampled_completion_tokens"] == 800


def test_screen_grid_cells_caps_and_batch_flags(tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "screen_grid_runner", Path(__file__).resolve().parents[1] / "scripts/screen_grid.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    out = tmp_path / "probe"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "screen_grid.py",
            "--out",
            str(out),
            "--cells",
            "l3-s4-norep",
            "l3-s3-rep",
            "--caps",
            "16384",
            "--eval-batch-size",
            "8",
            "--prepare-only",
        ],
    )
    runner.main()
    plan = json.loads((out / "plan.json").read_text())
    assert plan["caps"] == [16384]
    assert set(plan["grid"]) == {"l3-s4-norep", "l3-s3-rep"}
    assert plan["maximum_planned_completions"] == 64
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "screen_grid.py",
            "--out",
            str(tmp_path / "bad"),
            "--cells",
            "nope",
            "--prepare-only",
        ],
    )
    with pytest.raises(SystemExit):
        runner.main()
