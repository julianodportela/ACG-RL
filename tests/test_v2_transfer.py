import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from acg_rl.tasks import solutions
from acg_rl.v2.engine import _score_row
from acg_rl.v2.space import load_eval_set, make_eval_set, parse_cell, save_eval_set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v2_train import bounded_batch, fork_source, trial_inputs  # noqa: E402
from v2_transfer_design import PANELS, ids  # noqa: E402


def test_frozen_design_matches_bytes_and_run_units():
    manifest = json.loads((PANELS / "design.json").read_text())
    for name, expected in manifest["protected"].items():
        assert hashlib.sha256((PANELS / f"{name}.jsonl").read_bytes()).hexdigest() == expected
    test, dev = [load_eval_set(PANELS / f"{k}.jsonl") for k in ("transfer", "feedback")]
    assert len(ids(test)) == 384 and len(ids(dev)) == 72 and not ids(test) & ids(dev)
    assert len(set(manifest["fresh_cells"]) & set(manifest["extrap_cells"])) == 0
    assert all(len(items) == 24 for items in test.values())
    assert all(len(items) == 12 for items in dev.values())
    for frozen in (test, dev):
        for tasks in frozen.values():
            assert all(solutions(task) == [task.answer] for task in tasks)
    assert len({tuple(item) for item in manifest["replication_order"]}) == 4
    assert sorted(manifest["block_order"]) == [
        [seed, arm] for seed in (11, 29) for arm in ("easy", "frontier", "hard")
    ]
    strata = manifest["strata"]
    assert len(set().union(*strata.values())) == sum(map(len, strata.values()))
    assert not set().union(*strata.values()) & set(manifest["fresh_cells"])


def test_exclusions_without_replacement_and_protected_training_cells(tmp_path):
    grid = [parse_cell(n) for n in ("L2S4NO0", "L2S4NO8")]
    old = make_eval_set(grid, 3, 17)
    # Same seed forces actual collisions with the earlier deterministic sequence.
    fresh = make_eval_set(grid, 3, 17, exclude_ids=ids(old))
    dev = make_eval_set(grid, 3, 17, exclude_ids=ids(old) | ids(fresh))
    paths = [tmp_path / f"{n}.jsonl" for n in ("old", "fresh", "dev")]
    for panel, path in zip((old, fresh, dev), paths, strict=True):
        save_eval_set(panel, path, {})
    args = SimpleNamespace(
        eval_set=paths[0],
        final_set=paths[1],
        feedback_set=paths[2],
        ood_cells=["L2S4NO8"],
        cells=None,
        exclude_set=[],
        eval_token_interval=50,
    )
    cells, excluded, final, feedback, _ = trial_inputs(args)
    assert cells == [grid[0]] and ids(final) == ids(fresh) and ids(feedback) == ids(dev)
    assert len(excluded) == 18
    args.cells = ["L2S4NO8"]
    with pytest.raises(ValueError, match="training cell"):
        trial_inputs(args)
    args.cells = None
    save_eval_set(old, paths[2], {})
    with pytest.raises(ValueError, match="share a puzzle"):
        trial_inputs(args)


def test_budget_bound_preserves_groups_and_batches():
    def draw(count, offset):
        return [(None, None, {"completions": [(range(4), "", True)] * 2}) for _ in range(count)]

    for remaining in range(1, 155):
        batch = bounded_batch(16, remaining, 10, draw)
        assert len(batch) == min(16, (remaining + 7) // 8)
        assert len(batch) * 8 < remaining + 10


def test_prefix_retains_parseable_answers_and_corrected_answers():
    class Tokenizer:
        @staticmethod
        def decode(tokens, **kwargs):
            return "".join(tokens)

    task = make_eval_set([parse_cell("L2S4RO0")], 1, 7)["L2S4RO0"][0]
    right = " ".join(map(str, task.answer))
    wrong = "0 0" if right != "0 0" else "1 1"
    start = "<think>reason"
    middle = start + f"</think><answer>{wrong}</answer>"
    end = middle + f"<answer>{right}</answer>"
    caps = [len(start), len(middle), len(end)]
    row = _score_row(task, "L2S4RO0", 0, list(end), end, False, Tokenizer(), caps)
    assert row["outcome_at_cap"] == dict(
        zip(map(str, caps), ("capped", "wrong", "correct"), strict=True)
    )
    assert row["correct"] and row["capped"]


def test_fork_rejects_changed_optimizer(tmp_path):
    parent = tmp_path / "parent"
    (parent / "ckpt/adapter").mkdir(parents=True)
    (parent / "final_adapter").mkdir()
    cfg = dict(model="m", revision="r", lora_r=8, lora_alpha=16, lr=0.1)
    (parent / "config.json").write_text(json.dumps(cfg))
    (parent / "DONE").write_text('{"step": 1}')
    files = {
        "checkpoint": "ckpt/adapter/adapter_model.safetensors",
        "final": "final_adapter/adapter_model.safetensors",
        "optimizer": "ckpt/optimizer.pt",
        "state": "ckpt/state.json",
    }
    expected = {}
    for key, filename in files.items():
        path = parent / filename
        path.write_bytes((parent / "DONE").read_bytes() if key == "state" else b"abc")
        expected[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = tmp_path / "design.json"
    manifest.write_text(json.dumps({"ancestry": dict(expected, run="parent")}))
    args = SimpleNamespace(**cfg, init_run=parent, init_manifest=manifest)
    assert fork_source(args) == parent / "ckpt"
    (parent / "ckpt/optimizer.pt").write_bytes(b"xyz")
    with pytest.raises(ValueError, match="content"):
        fork_source(args)


def test_complete_evidence_and_paired_interaction(tmp_path):
    import gzip

    from acg_rl.v2.engine import summarize
    from acg_rl.v2.evidence import contrast, describe, evaluation

    panel = {"a": {"p1", "p2"}, "b": {"p3"}}

    def make(name, successes, capped=(), late=()):
        folder = tmp_path / name
        folder.mkdir()
        rows = []
        for cell, puzzles in panel.items():
            for puzzle in puzzles:
                for sample in range(2):
                    ok = puzzle in successes
                    failure = "capped" if puzzle in capped else "wrong"
                    kind = "correct" if ok else failure
                    rows.append(
                        dict(
                            cell=cell,
                            task_id=puzzle,
                            sample=sample,
                            outcome=kind,
                            correct=ok,
                            n_tokens=8 if puzzle in capped or puzzle in late else 3,
                            capped=puzzle in capped,
                            correct_at_cap={"4": ok and puzzle not in late},
                            outcome_at_cap={"4": "capped" if puzzle in late else kind},
                        )
                    )
        (folder / "summary.json").write_text(json.dumps(summarize(rows, [4])))
        with gzip.open(folder / "rows.jsonl.gz", "wt") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return folder, rows, evaluation(folder, panel, 2, 8)

    a, rows, high = make("high", {"p3"})
    _, _, low = make("low", set())
    assert describe(high, panel, 8)["accuracy"] == 0.5
    assert describe(high, panel, 4)["outcomes"]["wrong"] == 4
    # Pairing both model-size effects on the same puzzles makes identical effects cancel.
    assert contrast([(1, high), (-1, low), (-1, high), (1, low)], panel, 4) == dict(
        estimate=0.0, lo=0.0, hi=0.0
    )
    assert contrast([(1, high), (-1, low)], panel, 8)["estimate"] == 0.5
    _, _, later = make("later", {"p1", "p3"}, late={"p1"})
    assert contrast([(1, later), (-1, high)], panel, 8, baseline_cap=4) == dict(
        estimate=0.25, lo=0.0, hi=0.5
    )
    clusters = {"p1": "shared structure", "p2": "shared structure", "p3": "other structure"}
    assert contrast([(1, later), (-1, high)], panel, 8, clusters=clusters) == dict(
        estimate=0.25, lo=0.25, hi=0.25
    )
    with pytest.raises(ValueError, match="more than one cell"):
        contrast([(1, high)], panel, 8, clusters=dict.fromkeys(clusters, "same structure"))
    # Both caps resample the same puzzles, so an identical effect cancels on every draw.
    assert contrast([(1, later), (-1, later)], panel, 8, baseline_cap=4) == dict(
        estimate=0.0, lo=0.0, hi=0.0
    )
    with pytest.raises(ValueError, match="smaller baseline"):
        contrast([(1, later)], panel, 4, baseline_cap=8)
    _, _, some_capped = make("some_capped", {"p3"}, capped={"p1"})
    fewer_failures = [(1, low), (-1, some_capped)]
    components = {
        k: contrast(fewer_failures, panel, 8, terminal_outcome=k)
        for k in ("capped", "wrong", "invalid")
    }
    assert components["capped"] == dict(estimate=-0.25, lo=-0.5, hi=0)
    assert components["wrong"] == dict(estimate=0.75, lo=0.5, hi=1)
    assert sum(x["estimate"] for x in components.values()) == 0.5
    with pytest.raises(ValueError, match="full generation budget"):
        contrast(fewer_failures, panel, 4, terminal_outcome="capped")
    with gzip.open(a / "rows.jsonl.gz", "at") as f:
        f.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        evaluation(a, panel, 2, 8)
    with gzip.open(a / "rows.jsonl.gz", "wt") as f:
        for row in rows[1:]:
            f.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="missing"):
        evaluation(a, panel, 2, 8)


def test_pending_report_keeps_every_planned_arm(tmp_path):
    from v2_transfer_results import report

    result = report(PANELS, tmp_path)
    assert not result["complete"]
    assert len(result["evaluations"]) == 17
    assert {row["status"] for row in result["evaluations"].values()} == {"pending"}
    assert not result["contrasts"] and not result["interventions"]
    saved = report(PANELS, tmp_path, saved_only=True)
    assert set(saved["evaluations"]) == {
        f"saved-{size}-{arm}" for size in ("8b", "14b") for arm in ("uniform", "joint_lr", "base")
    }
    assert not saved["complete"] and not saved["contrasts"]


def test_direct_group_selector_distinguishes_equal_accuracy_cells():
    from acg_rl.v2.curricula import make_selector

    cells = [parse_cell(k) for k in ("L2S4NO0", "L2S4NO8")]
    direct, marginal = [make_selector(a, cells) for a in ("mixed_lr", "joint_lr")]
    for _ in range(8):
        outcomes = [
            (cells[0], [0] * 8),
            (cells[0], [1] * 8),
            (cells[1], [0, 1] * 4),
            (cells[1], [1, 0] * 4),
        ]
        direct.update(outcomes)
        marginal.update(outcomes)
    assert marginal.estimates() == pytest.approx([0.5, 0.5])
    lo, hi = direct.estimates()
    assert lo < 0.15 and hi > 0.85 and direct.probs()[1] > 0.9
    assert direct.snapshot()["target"] == "mixed_group"


def test_direct_followup_shares_running_controls_and_keeps_its_own_endpoint(tmp_path):
    from v2_transfer_launch import planned_jobs
    from v2_transfer_results import report

    design = json.loads((PANELS / "design.json").read_text())
    [direct] = list(planned_jobs("direct", design))
    control = next(j for j in planned_jobs("replicate", design) if j[0] == "rep-8b-joint_lr")
    assert direct[1:6] == control[1:6]
    assert ["joint_lr" if v == "mixed_lr" else v for v in direct[-1]] == control[-1]
    endpoint = report(PANELS, tmp_path, direct=True)
    assert set(endpoint["evaluations"]) == {"rep-8b-joint_lr", "rep-8b-uniform", "direct-8b"}
    assert not endpoint["complete"] and not endpoint["contrasts"]


def test_exchangeable_mixed_rate_conditions_on_the_cell_success_total():
    from v2_mixed_replay import frozen_mixing

    ev = dict(samples=4, caps=[16], scores={16: {"c": {"always-fails": 0, "always-solves": 4}}})
    assert frozen_mixing(ev, ["c"]) == pytest.approx(dict(observed=0, exchangeable=1 - 2 / 70))


def test_relabeling_orbit_matches_independent_structural_canonicalization():
    from dataclasses import replace

    from v2_structure_overlap import equivalent_ids

    from acg_rl.focused_calibration import structure_id
    from acg_rl.tasks import Clue, Task

    cfg = parse_cell("L3S4RO0")
    task = make_eval_set([cfg], 1, 33)["L3S4RO0"][0]

    def renamed(code):
        return tuple((code[i] + 2) % cfg.symbols for i in (2, 0, 1))

    other = Task(
        replace(cfg, overlap=0.8),
        tuple(Clue(renamed(c.guess), c.exact, c.misplaced) for c in reversed(task.clues)),
        renamed(task.answer),
    )
    assert task.id != other.id and structure_id(task) == structure_id(other)
    orbit = equivalent_ids(task)
    assert {task.id, other.id} <= orbit and orbit == equivalent_ids(other)
    assert replace(task, config=replace(cfg, symbols=5)).id not in orbit


def test_structural_sensitivity_keeps_equal_cell_weights_and_excludes_seen_puzzles():
    from v2_structure_overlap import SAVED, sensitivity

    panel = {"a": {"first", "seen"}, "b": {"second", "third"}}
    eligible = {"a": ["first"], "b": ["second", "third"]}
    evaluations = {}
    for key in SAVED:
        counts = {
            "a": {"first": 4 if key == "14b-joint_lr" else 0, "seen": 4},
            "b": {"second": 0, "third": 0},
        }
        evaluations[key] = dict(scores={16384: counts}, panel=panel, samples=4)
    result = sensitivity(evaluations, eligible)
    assert result["complete"]
    assert result["policies"]["14b-joint_lr"] == dict(correct=4, attempts=12, accuracy=0.5)
    assert result["contrasts"]["14b minus 8b"] == dict(estimate=0.5, lo=0.5, hi=0.5)


def test_preservation_checks_report_and_archive_before_copy(tmp_path):
    from v2_export import write_archive
    from v2_preserve_transfer import preserve

    source, dest = tmp_path / "collector", tmp_path / "project"
    source.mkdir()
    files = {
        "results.md": b"summary\n",
        "results.json": b'{"complete":true}\n',
        "accounting.tsv": b"JobIDRaw|State\n1|COMPLETED\n",
    }
    for name, data in files.items():
        (source / name).write_bytes(data)
    write_archive(source, {f"study/{k}": v for k, v in files.items()}, "test")
    assert preserve(source, dest)
    assert (dest / "results.json").read_bytes() == files["results.json"]
    (source / "results.json").write_text('{"complete":false}')
    with pytest.raises(ValueError, match="differs"):
        preserve(source, dest)
    assert (dest / "results.json").read_bytes() == files["results.json"]


def test_raw_preservation_copies_finished_chunks_and_waits_for_final_training_state(tmp_path):
    from v2_rescore_texts import preserve_production

    name = "transfer28-rep-8b-uniform"
    runs, out = tmp_path / "runs", tmp_path / "raw"
    run = runs / name
    chunks = run / "eval/final/chunks"
    chunks.mkdir(parents=True)
    chunk = chunks / "000.jsonl.gz"
    chunk.write_bytes(b"finalized raw response chunk")
    (run / "train_log.jsonl").write_text("first update\n")
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"production": {name: {}}}))
    assert not preserve_production(runs, ledger, out)
    assert (out / name / "eval/final/chunks/000.jsonl.gz").read_bytes() == chunk.read_bytes()
    assert not (out / name / "train_log.jsonl").exists()
    (run / "final_adapter").mkdir()
    for filename in (
        "DONE",
        "config.json",
        "rollouts.jsonl.gz",
        "eval/final/summary.json",
        "final_adapter/adapter_model.safetensors",
        "final_adapter/adapter_config.json",
    ):
        (run / filename).write_bytes(b"completed")
    assert preserve_production(runs, ledger, out)
    assert json.loads((out / "inventory.json").read_text())["complete"]
    chunk.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="Existing copy differs"):
        preserve_production(runs, ledger, out)


def test_saved_fresh_readout_waits_for_every_cell_and_replays_the_captured_rows(tmp_path):
    from v2_saved_readout import HISTORY, STUDY, capture, readout

    source, dest = tmp_path / "partial", tmp_path / "captured"
    (source / "chunks").mkdir(parents=True)
    (source / "layout.json").write_text('{"cells": ["a", "b"], "chunk_cells": 1}')
    (source / "chunks/000.jsonl.gz").touch()
    cells = {"a": {"p1"}, "b": {"p2"}}
    assert not capture(source, dest, cells, cells, {}, "", {}, "unused")
    assert not dest.exists()
    (source / "chunks/001.jsonl.gz").touch()
    # An adapter path on a purported base policy must be rejected even without an adapter digest.
    (source / "meta.json").write_text(json.dumps(dict(model="m", revision="r", adapter="/weights")))
    base = dict(model="m", revision="r", adapter_sha256=None)
    with pytest.raises(ValueError, match="source policy differs"):
        capture(source, dest, cells, cells, {}, "", base, "unused")
    out = STUDY / "fresh-saved"
    result = readout(STUDY, HISTORY, out)
    assert json.loads((out / "results.json").read_text()) == result
    first = result["policies"]["8b-uniform"]
    assert first["scores"]["16384"]["attempts"] == 576
    assert (
        sum(first["capped_at_16384_then"].values())
        == first["scores"]["16384"]["outcomes"]["capped"]
    )


def test_full_saved_archive_replays_both_base_controls_and_all_paired_contrasts(tmp_path):
    from v2_closeout import verified_unpack
    from v2_transfer_results import report

    bundle = PANELS.parent / "saved-transfer"
    verified_unpack(bundle, tmp_path)
    published = json.loads((bundle / "results.json").read_text())
    assert published == json.loads((tmp_path / "study/results.json").read_text())
    replay = report(tmp_path / "study/panels", tmp_path / "study/runs", saved_only=True)
    assert replay["complete"] and len(replay["evaluations"]) == 6
    assert len(replay["contrasts"]) == 7 and replay["contrasts"] == published["contrasts"]
    for key, policy in replay["evaluations"].items():
        assert policy["panels"] == published["evaluations"][key]["panels"]
        meta = policy["metadata"]
        assert meta["terminal_texts_checked"] == policy["rows"] == 1536
        assert len(meta["source_chunks_sha256"]) == 8
        assert (meta["adapter"] is None) == key.endswith("-base")
