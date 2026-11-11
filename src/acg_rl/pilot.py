"""Frozen finite task support and CPU analysis for an ordinary GRPO pilot."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from acg_rl.calibration import restore_calibration_inputs
from acg_rl.curriculum import Benchmarks
from acg_rl.data import digest, read_tasks
from acg_rl.focused_calibration import FOCUS, clue_features, prepare_cohorts, structure_id
from acg_rl.tasks import Clue, Task, code_space, feedback

ROOT = Path(__file__).resolve().parents[2]


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def reachable_tasks():
    """Enumerate informative-clue paths, stopping at uniqueness as the generator does."""
    codes = code_space(FOCUS.length, FOCUS.symbols, FOCUS.repeats)
    found = {}
    for secret in codes:
        seen = set()

        def visit(candidates, clues, secret=secret, seen=seen):
            key = tuple(sorted((c.guess, c.exact, c.misplaced) for c in clues))
            if key in seen:
                return
            seen.add(key)
            if len(candidates) == 1:
                task = Task(FOCUS, tuple(sorted(clues, key=lambda c: c.guess)), secret)
                found[task.id] = task
                return
            if len(clues) >= FOCUS.max_clues:
                return
            for guess in codes:
                if guess == secret or any(c.guess == guess for c in clues):
                    continue
                result = feedback(secret, guess)
                narrowed = tuple(c for c in candidates if feedback(c, guess) == result)
                if len(narrowed) < len(candidates):
                    visit(narrowed, (*clues, Clue(guess, *result)))

        visit(codes, ())
    return found


def descriptions(tasks):
    return dict(
        count=len(tasks),
        structures=len({structure_id(t) for t in tasks}),
        per_secret={
            " ".join(map(str, c)): n for c, n in sorted(Counter(t.answer for t in tasks).items())
        },
        clue_counts=dict(Counter(len(t.clues) for t in tasks)),
        patterns=dict(Counter(clue_features(t)["pattern"] for t in tasks)),
    )


def plan_splits(benchmarks, seed=3042):
    found = reachable_tasks()
    excluded = benchmarks.excluded_ids | {t.id for t in prepare_cohorts(benchmarks)["fresh"]}
    past = {structure_id(t) for t in found.values() if t.id in excluded}
    groups = defaultdict(list)
    for task in found.values():
        if task.id not in excluded:
            groups[structure_id(task)].append(task)
    if len(found) != 537 or len(groups) != 51 or sum(map(len, groups.values())) != 497:
        raise ValueError("Frozen finite task support or historical exclusions changed")

    def rank(value):
        return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()

    full = {
        kind: sorted(
            (
                s
                for s, g in groups.items()
                if s not in past and len(g) == 12 and (g[0].answer[0] == g[0].answer[1]) == kind
            ),
            key=rank,
        )
        for kind in (False, True)
    }
    test_groups = full[False][:4] + full[True][:2]
    dev_groups = full[False][4:8] + full[True][2:4]
    reserved = set(test_groups + dev_groups)
    if len(reserved) != 12:
        raise ValueError("Insufficient new structures for frozen holdouts")
    splits = {"train": [], "dev": [], "test": []}
    for s in test_groups:
        splits["test"].extend(groups[s])
    for s in dev_groups:
        for code in sorted({t.answer for t in groups[s]}):
            options = sorted((t for t in groups[s] if t.answer == code), key=lambda t: rank(t.id))
            splits["dev"].extend(options[: 2 if code[0] == code[1] else 1])
    for code in code_space(2, 3, True):
        options = sorted(
            (t for s, g in groups.items() if s not in reserved for t in g if t.answer == code),
            key=lambda t: rank(t.id),
        )
        if len(options) < 28:
            raise ValueError("Training secret-code quota is infeasible")
        splits["train"].extend(options[:28])
    monitor = []
    for i, s in enumerate(dev_groups):
        pool = [t for t in splits["dev"] if structure_id(t) == s]
        wanted = sorted({t.answer for t in pool})
        if i < 4:
            wanted = wanted[:3] if i % 2 == 0 else wanted[3:]
        for code in wanted:
            monitor.append(
                sorted((t for t in pool if t.answer == code), key=lambda t: rank(t.id))[0]
            )
    if [len(splits[k]) for k in ("train", "dev", "test")] != [252, 36, 72] or len(monitor) != 18:
        raise ValueError("Frozen split counts changed")
    for left in splits:
        for right in splits:
            if left != right and {structure_id(t) for t in splits[left]} & {
                structure_id(t) for t in splits[right]
            }:
                raise ValueError("Structural leakage between splits")
    return (
        splits,
        monitor,
        dict(
            reachable_ids=len(found),
            reachable_structures=51,
            excluded_ids=sorted(set(found) & excluded),
            historical_structures=sorted(past),
            quarantined_structures=sorted(reserved),
        ),
    )


def prepare_data(destination, protocol, seed=3042):
    bundle = ROOT / "results/calibration-2026-10-18"
    historical = ROOT / "data/calibration-v1"
    restore_calibration_inputs(historical, bundle / "artifacts.tar.gz", bundle / "inventory.json")
    splits, monitor, support = plan_splits(Benchmarks.load(historical), seed)
    if destination.exists():
        return load_data(destination, protocol, seed)
    destination.mkdir(parents=True)
    artifacts = {}
    for split, tasks in splits.items():
        path = destination / f"{split}.jsonl"
        path.write_text(
            "".join(
                json.dumps(
                    dict(
                        split=split,
                        **t.to_dict(),
                        solver_prompt=protocol.prompt(t),
                        protocol_version=protocol.version,
                    )
                )
                + "\n"
                for t in tasks
            )
        )
        artifacts[split] = dict(file=path.name, sha256=digest(path), **descriptions(tasks))
    manifest = dict(
        schema_version=2,
        experiment="ordinary-grpo-solver-pilot-v2",
        data_seed=seed,
        protocol_sha256=protocol.sha256,
        artifacts=artifacts,
        monitoring_ids=[t.id for t in monitor],
        support=support,
        note="Held-out structure variants not listed in a split remain quarantined. "
        "Training repeats allowed. Final test is not automatically scored.",
    )
    save_json(destination / "manifest.json", manifest)
    return load_data(destination, protocol, seed)


def load_data(destination, protocol, seed=3042):
    manifest = json.loads((destination / "manifest.json").read_text())
    if manifest["protocol_sha256"] != protocol.sha256 or manifest["data_seed"] != seed:
        raise ValueError("Dataset protocol or allocation seed mismatch")
    splits = {}
    for split in ("train", "dev", "test"):
        entry = manifest["artifacts"][split]
        path = destination / f"{split}.jsonl"
        if entry["file"] != path.name or digest(path) != entry["sha256"]:
            raise ValueError("Frozen dataset checksum mismatch")
        label, splits[split] = read_tasks(path)
        for row, task in zip(
            (json.loads(line) for line in path.read_text().splitlines()), splits[split], strict=True
        ):
            if (
                row.get("solver_prompt") != protocol.prompt(task)
                or row.get("protocol_version") != protocol.version
            ):
                raise ValueError("Frozen solver prompt or response contract changed")
        if label != split or json.loads(json.dumps(descriptions(splits[split]))) != {
            k: entry[k] for k in descriptions(splits[split])
        }:
            raise ValueError("Dataset label or coverage metadata mismatch")
    # Recompute allocation independently of saved IDs: an edited manifest cannot
    # bless moved test rows or a relaxed quarantine merely by updating checksums.
    benchmark = Benchmarks.load(ROOT / "data/calibration-v1")
    expected, monitoring, support = plan_splits(benchmark, seed)
    if (
        splits != expected
        or manifest["monitoring_ids"] != [t.id for t in monitoring]
        or manifest["support"] != support
    ):
        raise ValueError("Dataset differs from its score-independent frozen allocation")
    return splits, monitoring, manifest


def metrics(rows):
    if not rows:
        return dict(completions=0)
    valid = sum(r["format_valid"] for r in rows)
    parseable = sum(r.get("answer_parseable", r["format_valid"]) for r in rows)
    correct = int(sum(r["reward"] for r in rows))
    per_task = defaultdict(list)
    for row in rows:
        per_task[row["task_id"]].append(row["reward"])
    return dict(
        completions=len(rows),
        puzzles=len(per_task),
        correct=correct,
        correct_and_valid_rate=correct / len(rows),
        final_answer_accuracy=correct / len(rows),
        format_valid_rate=valid / len(rows),
        answer_parseable_rate=parseable / len(rows),
        accuracy_given_parseable=correct / parseable if parseable else None,
        valid_wrong_answers=sum(
            r.get("answer_parseable", r["format_valid"]) and not r["reward"] for r in rows
        ),
        thinking_closed_rate=sum(r["thinking_closed"] for r in rows) / len(rows),
        token_limit_rate=sum(r["token_limit_hit"] for r in rows) / len(rows),
        eos_rate=sum(r["eos_observed"] for r in rows) / len(rows),
        completion_tokens=sum(r["output_tokens"] for r in rows),
        prompt_tokens=sum(r["input_tokens"] for r in rows),
        per_prompt_accuracy={k: sum(v) / len(v) for k, v in sorted(per_task.items())},
        output_code_counts=dict(
            Counter(
                " ".join(map(str, r["parsed_final_code"]))
                if r.get("answer_parseable", r["format_valid"])
                else "invalid"
                for r in rows
            )
        ),
    )
