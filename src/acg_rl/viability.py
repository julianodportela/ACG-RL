"""CPU-only prompt construction, frozen planning and analysis for the viability matrix."""

import json
from collections import Counter

from acg_rl.calibration import CONDITIONS, condition_metrics, probe_prompt
from acg_rl.comparison import MODEL_REVISION
from acg_rl.focused_calibration import clue_features, prepare_cohorts
from acg_rl.tasks import TaskConfig, code_space, parse_answer

PROMPTS = ("original", "length-matched-v1", "explicit-rules-v1", "worked-feedback-v1")
_PLACEHOLDERS = "xyzwvutsrqponmlkjihgfedcba"
_COUNT_WORDS = {
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
}


def code_placeholders(length):
    """Distinct answer-field names matching a code length: x and y for length two."""
    if length <= len(_PLACEHOLDERS):
        return list(_PLACEHOLDERS[:length])
    return [f"c{index}" for index in range(1, length + 1)]


def placeholder_names(length):
    names = code_placeholders(length)
    return ", ".join(names[:-1]) + " and " + names[-1]


def count_word(number):
    return _COUNT_WORDS.get(number, str(number))


def format_instruction(config):
    """The answer-format sentence, generalized from length two to any TaskConfig."""
    return (
        f"Return the code as exactly {count_word(config.length)} integers separated by a "
        f"space inside one answer tag: <answer>{' '.join(code_placeholders(config.length))}"
        f"</answer>. Replace {placeholder_names(config.length)} with legal symbols."
    )


def rules_text(config):
    return (
        "The secret must satisfy every clue. Exact counts matching symbols in the same "
        "position. Total matches counts matching symbol occurrences regardless of position: "
        "for each symbol, use the smaller of its count in the guess and its count in the "
        "secret, then add across symbols. Misplaced equals total matches minus exact. Count "
        "each occurrence once. A symbol absent from the guess cannot contribute a match to "
        "that clue. Exact=0 and misplaced=0 means every symbol in that guess is absent from "
        "the secret. Repeated symbols are "
        f"{'allowed' if config.repeats else 'not allowed'} in this puzzle."
    )


EXAMPLES = (
    "Feedback examples only; letters illustrate the rules and are not puzzle answers.\n"
    "If the secret were A B and the guess B A, feedback would be exact=0, misplaced=2.\n"
    "If the secret were A A and the guess A B, feedback would be exact=1, misplaced=0: "
    "B is absent, and the guess contains only one A.\n"
    "If the secret were C C and the guess A B, feedback would be exact=0, misplaced=0.\n"
)


def matrix_prompt(task, condition, version):
    """Never consult task.answer; examples and control wording are fixed in advance."""
    if version not in PROMPTS or condition not in CONDITIONS:
        raise ValueError("Unsupported matrix prompt version or condition")
    if version == "original":
        return probe_prompt(task, condition)
    if version == "length-matched-v1":
        return (
            probe_prompt(task, condition).rsplit("\n", 1)[0]
            + "\n"
            + format_instruction(task.config)
        )
    original = task.prompt().splitlines()
    header = original[0]
    if condition == "no_clues":
        header = header.replace("Find the unique secret code", "Guess a secret code")
    parts = [header, rules_text(task.config)]
    if version == "worked-feedback-v1":
        parts.append(EXAMPLES.rstrip())
        parts.append(
            "Now solve the actual numeric puzzle below using its clues."
            if condition == "clues"
            else "Now guess the actual numeric code below without clues."
        )
    if condition == "clues":
        parts.extend(original[2:-1])
    else:
        parts.append("No clues are provided. Choose one legal code; the secret is not determined.")
    parts.append(format_instruction(task.config))
    return "\n".join(parts)


def load_matrix(path):
    matrix = json.loads(path.read_text())
    if matrix["model"] != dict(id="Qwen/Qwen3-1.7B", revision=MODEL_REVISION):
        raise ValueError("Matrix requires the pinned Qwen3-1.7B model")
    if matrix["protocol"]["samples_per_prompt"] != 4 or matrix["protocol"]["optimizer_updates"]:
        raise ValueError("Matrix must use four completions and zero optimizer updates")
    if matrix["protocol"]["conditions"] != list(CONDITIONS):
        raise ValueError("Both clue conditions are required")
    if [a["id"] for a in matrix["arms"]] != [f"A{i}" for i in range(8)]:
        raise ValueError("Expected the eight ordered matrix arms")
    for arm in matrix["arms"]:
        if arm["prompt"] not in PROMPTS or arm["num_generations"] != 4:
            raise ValueError("Unknown prompt or sample count")
        if arm["min_p"] is not None or arm["repetition_penalty"] != 1:
            raise ValueError("Keep min-p disabled and repetition penalty unchanged")
        if arm["stage"] not in (1, 2) or type(arm["enable_thinking"]) is not bool:
            raise ValueError("Invalid stage or thinking mode")
        if arm["max_completion_length"] < 1 or arm["temperature"] <= 0:
            raise ValueError("Invalid generation limits")
        if not 0 < arm["top_p"] <= 1 or arm["top_k"] < 0:
            raise ValueError("Invalid sampling recipe")
    return matrix


def prepare_matrix(matrix, benchmarks, stage):
    cohorts = prepare_cohorts(benchmarks)
    tasks = cohorts["fresh"]
    if [t.id for t in tasks] != matrix["data"]["screening_task_ids"]:
        raise ValueError("Regenerated puzzles differ from the frozen focused-run IDs")
    arms = [a for a in matrix["arms"] if a["stage"] == stage]
    budget = matrix["budgets"][f"stage_{stage}"]
    completions_per_arm = len(tasks) * 4 * len(CONDITIONS)
    if (
        [a["id"] for a in arms] != budget["arms"]
        or completions_per_arm * len(arms) != budget["maximum_completions"]
        or completions_per_arm * sum(a["max_completion_length"] for a in arms)
        != budget["maximum_possible_completion_tokens"]
    ):
        raise ValueError("Matrix budgets disagree with the frozen comparisons")
    plan = dict(
        experiment="model-viability-inference",
        stage=stage,
        model=matrix["model"],
        seed=matrix["protocol"]["sample_seed"],
        benchmark_manifest_sha256=benchmarks.manifest_sha256,
        tasks=[t.to_dict() for t in tasks],
        features={t.id: clue_features(t) for t in tasks},
        rendered_user_prompts={
            version: {c: {t.id: matrix_prompt(t, c, version) for t in tasks} for c in CONDITIONS}
            for version in dict.fromkeys(a["prompt"] for a in arms)
        },
        arms=arms,
        budget=budget,
        optimizer_updates=0,
        final_tests_scored=False,
    )
    return tasks, plan


def summarize_arm(rows, tasks):
    known = {t.id: t for t in tasks}
    groups = Counter((r["task_id"], r["condition"]) for r in rows)
    if any(k[0] not in known or k[1] not in CONDITIONS or n != 4 for k, n in groups.items()):
        raise ValueError("Expected one complete group per puzzle and condition")

    def metrics(selected):
        result = {}
        for condition in CONDITIONS:
            subset = [r for r in selected if r["condition"] == condition]
            if not subset:
                continue
            m = condition_metrics(subset)
            codes = Counter()
            for row in subset:
                code = parse_answer(row["text"], known[row["task_id"]].config)
                codes[" ".join(map(str, code)) if code is not None else "invalid"] += 1
            m.update(
                output_code_counts=dict(codes),
                eos_rate=sum(r.get("eos_observed", False) for r in subset) / len(subset),
                nonzero_advantages=sum(abs(r["advantage"]) > 1e-8 for r in subset),
                thinking_closed=sum(r.get("thinking_closed") is True for r in subset),
                reasoning_tokens=sum(r.get("reasoning_tokens") or 0 for r in subset),
                reasoning_tokens_note="For thinking arms, tokens before </think>; "
                "unclosed outputs count their full generated length. Not an accuracy metric.",
            )
            result[condition] = m
        return result

    conditions = metrics(rows)
    paired = {}
    if all(c in conditions for c in CONDITIONS):
        left = conditions["clues"]["per_prompt_accuracy"]
        right = conditions["no_clues"]["per_prompt_accuracy"]
        paired = {key: left[key] - right[key] for key in sorted(left.keys() & right.keys())}
    features = {t.id: clue_features(t) for t in tasks}
    # Structure ids are config-local: identical clue tuples under different
    # alphabet sizes or repetition rules must not merge into one cell.
    structures = sorted(
        {(known[task_id].config.key, f["structure_id"]) for task_id, f in features.items()}
    )
    return dict(
        completions=len(rows),
        expected_completions=len(tasks) * 8,
        complete=len(rows) == len(tasks) * 8,
        conditions=conditions,
        per_puzzle={t.id: metrics([r for r in rows if r["task_id"] == t.id]) for t in tasks},
        per_structure={
            f"{config_key}:{structure}": metrics(
                [
                    r
                    for r in rows
                    if known[r["task_id"]].config.key == config_key
                    and features[r["task_id"]]["structure_id"] == structure
                ]
            )
            for config_key, structure in structures
        },
        per_pattern={
            p: metrics([r for r in rows if features[r["task_id"]]["pattern"] == p])
            for p in sorted({f["pattern"] for f in features.values()})
        },
        per_secret={
            " ".join(map(str, code)): metrics(
                [r for r in rows if known[r["task_id"]].answer == code]
            )
            for code in sorted({t.answer for t in tasks})
        },
        paired_clue_minus_no_clue=paired,
        clue_minus_no_clue_accuracy=sum(paired.values()) / len(paired) if paired else None,
        sampled_completion_tokens=sum(r["output_tokens"] for r in rows),
        sampled_prompt_tokens=sum(r["input_tokens"] for r in rows),
        optimizer_updates=0,
        uniform_legal_guess_accuracy={
            key: uniform_guess_rate(key) for key in sorted({t.config.key for t in tasks})
        },
    )


def uniform_guess_rate(config_key):
    config = TaskConfig(**json.loads(config_key))
    return 1 / len(code_space(config.length, config.symbols, config.repeats))


def matrix_summary(plan, summaries):
    comparisons = {}
    for arm in plan["arms"]:
        control = arm["compare_to"]
        if arm["id"] not in summaries or control not in summaries:
            continue
        a, b = summaries[arm["id"]], summaries[control]
        if not a.get("complete") or not b.get("complete"):
            continue
        if any(s.get("status", "completed") != "completed" for s in (a, b)):
            continue
        left = a["conditions"]["clues"]["per_prompt_accuracy"]
        right = b["conditions"]["clues"]["per_prompt_accuracy"]
        differences = {key: left[key] - right[key] for key in sorted(left)}
        comparisons[arm["id"]] = dict(
            control=control,
            per_puzzle_accuracy_difference=differences,
            mean_accuracy_difference=sum(differences.values()) / len(differences),
        )
    return dict(
        arms=summaries,
        comparisons=comparisons,
        completions=sum(s.get("completions", 0) for s in summaries.values()),
        sampled_completion_tokens=sum(
            s.get("sampled_completion_tokens", 0) for s in summaries.values()
        ),
        optimizer_updates=0,
        interpretation="Descriptive puzzle-level comparisons; structures and repeated outputs "
        "are correlated. No automatic winner, 50% gate, or training launch.",
    )
