"""Normalise downloaded public datasets into one JSONL schema with attributes.

Record: {"id", "q", "a", "kind" (math|numeric|mcq), "attrs": {name: value}}.
Every split is deterministic (fixed seed) and evaluation problems are removed from training
pools by normalised-text match. Run with the data-prep environment (needs pyarrow).

The answer-type attribute (atype) uses the grader's normaliser. The pools used for training were
built with grade-2 (2026-12-09); the grade-3 normaliser would relabel atype for 133 of the
~102k training problems (3 MATH, 9 DeepScaleR, 119 Polaris), so the saved pool files, not a
re-run of this script, are the canonical training data.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acg_rl.real.grade import last_boxed, normalize, to_number  # noqa: E402

SEED = 20261209


def key(text: str) -> str:  # same as acg_rl.real.data.problem_key
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", "", text.lower()).encode()).hexdigest()


def answer_type(ans: str) -> str:
    s = normalize(ans)
    n = to_number(s)
    if n is not None:
        return "int" if n.denominator == 1 else "frac"
    if re.fullmatch(r"[a-z ]+", s or ""):
        return "text"
    if s[:1] in "([" or "," in s or "\\cup" in s:
        return "tuple"
    return "expr"


def length_bins(rows, field="q", names=("short", "medium", "long")):
    lens = sorted(len(r[field]) for r in rows)
    cuts = [lens[len(lens) * (i + 1) // len(names)] for i in range(len(names) - 1)]
    return cuts


def length_bin(n, cuts, names=("short", "medium", "long")):
    for cut, name in zip(cuts, names, strict=False):
        if n < cut:
            return name
    return names[-1]


def write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  {path.parent.name}/{path.name}: {len(rows)}")


def read_parquet(path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def read_jsonl(path):
    with open(path, encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f if line.strip()]


def eval_sets(raw: Path, out: Path):
    """Small public test sets. Returns the set of normalised problem keys to exclude from pools."""
    keys = set()
    sets = {}
    rows = read_parquet(raw / "Maxwell-Jia__AIME_2024/aime_2024_problems.parquet")
    sets["aime24"] = [dict(q=r["Problem"], a=str(r["Answer"]), src=r["ID"]) for r in rows]
    rows = []
    for part in ("I", "II"):
        rows += read_jsonl(raw / f"opencompass__AIME2025/aime2025-{part}.jsonl")
    sets["aime25"] = [dict(q=r["question"], a=str(r["answer"])) for r in rows]
    rows = read_parquet(raw / "zwhe99__amc23/data/test-00000-of-00001.parquet")
    sets["amc23"] = [dict(q=r["question"], a=str(r["answer"])) for r in rows]
    rows = read_parquet(raw / "AI-MO__aimo-validation-amc/data/train-00000-of-00001.parquet")
    sets["amc2223"] = [dict(q=r["problem"], a=str(r["answer"])) for r in rows]
    for name, items in sets.items():
        recs = []
        for i, r in enumerate(items):
            keys.add(key(r["q"]))
            recs.append(dict(id=f"{name}/{i}", q=r["q"], a=r["a"], kind="math", attrs={}))
        write(out / "evalsets" / f"{name}.jsonl", recs)
    return keys


def prep_math(raw: Path, out: Path, exclude: set):
    base = raw / "EleutherAI__hendrycks_math"
    subjects = sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith("."))
    split_rows = {"train": [], "test": []}
    for subject in subjects:
        for split in split_rows:
            for i, r in enumerate(read_parquet(base / subject / f"{split}-00000-of-00001.parquet")):
                m = re.search(r"(\d)", r["level"])
                ans = last_boxed(r["solution"])
                if not m or ans is None:
                    continue
                split_rows[split].append(
                    dict(src=f"{split}/{subject}/{i}", q=r["problem"], a=ans, subject=subject,
                         level=int(m.group(1)))
                )
    h4 = read_jsonl(raw / "HuggingFaceH4__MATH-500/test.jsonl")
    h4_keys = {key(r["problem"]) for r in h4}
    cuts = length_bins(split_rows["train"])

    def rec(r, rid):
        return dict(
            id=rid, q=r["q"], a=r["a"], kind="math",
            attrs=dict(subject=r["subject"], level=str(r["level"]), atype=answer_type(r["a"]),
                       qlen=length_bin(len(r["q"]), cuts), diagram=str(int("[asy]" in r["q"]))),
        )

    eval_keys = h4_keys | exclude
    train = [rec(r, f"math/{r['src']}") for r in split_rows["train"] if key(r["q"]) not in eval_keys]
    test500 = []
    by_key = {key(r["q"]): r for r in split_rows["test"]}
    for i, r in enumerate(h4):
        src = by_key.get(key(r["problem"]))
        subject = r["subject"].lower().replace(" & ", "_and_").replace(" ", "_")
        row = dict(q=r["problem"], a=r["answer"], subject=subject, level=int(r["level"]))
        test500.append(rec(row, f"math/test500/{i}"))
        if src is None:
            print(f"  note: MATH-500 item {i} not matched in test parquet")
    rest = [r for r in split_rows["test"] if key(r["q"]) not in h4_keys]
    rng = random.Random(SEED)
    rng.shuffle(rest)
    # Stratified dev set: equal count per (subject, level) cell where available.
    cells = {}
    for r in rest:
        cells.setdefault((r["subject"], r["level"]), []).append(r)
    dev, extra = [], []
    per = 1050 // len(cells) + 1
    for _, items in sorted(cells.items()):
        dev += items[:per]
        extra += items[per:]
    # MATH train and test share some problems. Drop test-split problems that also sit in the train pool
    # from dev and heldout_rest (after the split, so the remaining items are unchanged: 4 dev and 6
    # heldout_rest problems in the 2026-12-09 data). The two train problems whose reference answer is
    # empty (number_theory/661, /663) stay in the pool so its indices match the saved prompt features;
    # the grader never matches an empty reference.
    train_keys = {key(r["q"]) for r in train}
    overlap = [r["src"] for r in dev + extra if key(r["q"]) in train_keys]
    dev = [r for r in dev if key(r["q"]) not in train_keys]
    extra = [r for r in extra if key(r["q"]) not in train_keys]
    print(f"  math: dropped {len(overlap)} dev/heldout problems duplicated in train: {overlap}")
    write(out / "math" / "train.jsonl", train)
    write(out / "math" / "test.jsonl", test500)
    write(out / "math" / "dev.jsonl", [rec(r, f"math/{r['src']}") for r in dev])
    write(out / "math" / "heldout_rest.jsonl", [rec(r, f"math/{r['src']}") for r in extra])
    print("  math train cells:", len({(r["attrs"]["subject"], r["attrs"]["level"]) for r in train}))
    return {key(r["q"]) for r in split_rows["test"]}


def prep_pool(name, items, out: Path, exclude: set, extra_attrs=None, dev=500, test=500):
    """Generic math pool with derived attributes; items: list of dict(q, a, ...)."""
    seen, rows = set(), []
    dropped = Counter()
    for r in items:
        k = key(r["q"])
        if k in exclude:
            dropped["eval_overlap"] += 1
            continue
        if k in seen:
            dropped["duplicate"] += 1
            continue
        if not r["a"] or len(r["a"]) > 160 or len(r["q"]) > 4000:
            dropped["bad_answer_or_long"] += 1
            continue
        seen.add(k)
        rows.append(r)
    rng = random.Random(SEED)
    rng.shuffle(rows)
    cuts = length_bins(rows)
    recs = []
    for i, r in enumerate(rows):
        attrs = dict(atype=answer_type(r["a"]), qlen=length_bin(len(r["q"]), cuts))
        if extra_attrs:
            attrs.update(extra_attrs(r))
        recs.append(dict(id=f"{name}/{i}", q=r["q"], a=r["a"], kind=r.get("kind", "math"), attrs=attrs))
    write(out / name / "dev.jsonl", recs[:dev])
    write(out / name / "test.jsonl", recs[dev : dev + test])
    write(out / name / "train.jsonl", recs[dev + test :])
    print(f"  {name}: dropped {dict(dropped)}")
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw, out = args.raw, args.out
    print("eval sets")
    exclude = eval_sets(raw, out)
    print("MATH")
    math_test_keys = prep_math(raw, out, exclude)
    exclude |= math_test_keys

    print("Polaris / DeepScaleR")
    polaris = read_jsonl(raw / "POLARIS-Project__Polaris-Dataset-53K/polaris-data-53K.jsonl")
    pdiff = {key(r["problem"]): r["difficulty"].split("/")[0] for r in polaris}
    ds = json.loads((raw / "agentica-org__DeepScaleR-Preview-Dataset/deepscaler.json").read_text())
    prep_pool(
        "dscaler",
        [dict(q=r["problem"], a=str(r["answer"])) for r in ds],
        out, exclude,
        extra_attrs=lambda r: dict(pdiff=pdiff.get(key(r["q"]), "none")),
    )
    prep_pool(
        "polaris",
        [dict(q=r["problem"], a=str(r["answer"]), d=r["difficulty"].split("/")[0]) for r in polaris],
        out, exclude,
        extra_attrs=lambda r: dict(pdiff=r["d"]),
    )

    print("GSM8K")
    def gsm(rows):
        items = []
        for r in rows:
            sol, ans = r["answer"].rsplit("####", 1)
            calcs = re.findall(r"<<([^>]*)>>", sol)
            ops = "".join(sorted({c for calc in calcs for c in calc.split("=")[0] if c in "+-*/"}))
            items.append(dict(q=r["question"], a=ans.strip().replace(",", ""), kind="numeric",
                              steps=str(min(len(calcs), 6)), ops=ops or "none"))
        return items
    train = gsm(read_parquet(raw / "openai__gsm8k/main/train-00000-of-00001.parquet"))
    test = gsm(read_parquet(raw / "openai__gsm8k/main/test-00000-of-00001.parquet"))
    test_keys = {key(r["q"]) for r in test}
    prep_pool("gsm8k", train, out, exclude | test_keys,
              extra_attrs=lambda r: dict(steps=r["steps"], ops=r["ops"]), dev=500, test=0)
    cuts = length_bins(train)
    write(out / "gsm8k" / "test.jsonl", [
        dict(id=f"gsm8k/test/{i}", q=r["q"], a=r["a"], kind="numeric",
             attrs=dict(atype=answer_type(r["a"]), qlen=length_bin(len(r["q"]), cuts),
                        steps=r["steps"], ops=r["ops"]))
        for i, r in enumerate(test)])

    print("MedQA")
    def med(rows):
        items = []
        for r in rows:
            opts = r["options"]
            text = r["question"].strip() + "\n\n" + "\n".join(f"{k}. {opts[k]}" for k in sorted(opts))
            items.append(dict(q=text, a=r["answer_idx"], kind="mcq", step=r["meta_info"]))
        return items
    base = raw / "GBaker__MedQA-USMLE-4-options"
    train = med(read_jsonl(base / "phrases_no_exclude_train.jsonl"))
    test = med(read_jsonl(base / "phrases_no_exclude_test.jsonl"))
    test_keys = {key(r["q"]) for r in test}
    prep_pool("medqa", train, out, test_keys, extra_attrs=lambda r: dict(step=r["step"]), dev=500, test=0)
    cuts = length_bins(train)
    write(out / "medqa" / "test.jsonl", [
        dict(id=f"medqa/test/{i}", q=r["q"], a=r["a"], kind="mcq",
             attrs=dict(atype="text", qlen=length_bin(len(r["q"]), cuts), step=r["step"]))
        for i, r in enumerate(test)])
    for name in ("math", "dscaler", "polaris", "gsm8k", "medqa"):
        rows = read_jsonl(out / name / "train.jsonl")
        for attr in sorted(rows[0]["attrs"]):
            print(f"  {name}.{attr}: {dict(sorted(Counter(r['attrs'][attr] for r in rows).items()))}")


if __name__ == "__main__":
    main()
