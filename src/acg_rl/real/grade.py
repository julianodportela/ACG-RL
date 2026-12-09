"""Final-answer extraction and grading for real datasets (math, numeric, multiple choice).

The grader never sees anything but the model's final segment and the reference answer.
Order of checks for math: exact match after normalisation, numeric equality, element-wise
tuple/interval comparison, then (only for symbolic answers) the math-verify library when it
is importable. Every arm is graded by the same function.
"""

import re
from fractions import Fraction

VERSION = "acg-real-grade-2"
_THINK_CLOSE = "</think>"


def final_segment(text: str, thinking: bool):
    """Text the answer may be read from: after the thinking block, or None if it never closed."""
    at = text.rfind(_THINK_CLOSE)
    if at >= 0:
        final = text[at + len(_THINK_CLOSE) :]
        return None if "<think>" in final else final
    return None if thinking else text


def last_boxed(text: str):
    """Content of the last \\boxed{...} (or \\fbox{...}); None when absent or unbalanced."""
    best = None
    for name in ("\\boxed", "\\fbox"):
        at = text.rfind(name)
        while at >= 0:
            rest = text[at + len(name) :]
            stripped = rest.lstrip()
            if stripped.startswith("{"):
                depth = 0
                for i, ch in enumerate(stripped):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            cand = (at, stripped[1:i])
                            if best is None or cand[0] > best[0]:
                                best = cand
                            break
                if best is not None and best[0] == at:
                    break
            at = text.rfind(name, 0, at)
    return None if best is None else best[1].strip()


_TEXT_WRAPPERS = ("\\text", "\\textbf", "\\textit", "\\mathrm", "\\mathbf", "\\mbox", "\\textrm",
                  "\\mathit", "\\operatorname", "\\textsf", "\\texttt")


def _unwrap(s: str, name: str) -> str:
    """Replace name{X} by X (balanced braces), repeatedly."""
    while True:
        at = s.find(name + "{")
        if at < 0:
            return s
        depth, start = 0, at + len(name)
        end = None
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            return s
        s = s[:at] + s[start + 1 : end] + s[end + 1 :]


def _fix_fracs(s: str) -> str:
    # \frac12 -> \frac{1}{2}; \frac1{2} -> \frac{1}{2}; \frac{1}2 -> \frac{1}{2}
    out, i = [], 0
    while i < len(s):
        if s.startswith("\\frac", i) or s.startswith("\\binom", i):
            name = "\\frac" if s.startswith("\\frac", i) else "\\binom"
            out.append(name)
            i += len(name)
            for _ in range(2):
                if i < len(s) and s[i] == "{":
                    depth = 0
                    j = i
                    while j < len(s):
                        if s[j] == "{":
                            depth += 1
                        elif s[j] == "}":
                            depth -= 1
                            if depth == 0:
                                break
                        j += 1
                    out.append(s[i : j + 1])
                    i = j + 1
                elif i < len(s) and s[i] != "\\":
                    out.append("{" + s[i] + "}")
                    i += 1
                else:
                    break
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


_UNIT_WORDS = re.compile(
    r"(?<=[\d\}\)])\s*(?:\\?(?:text|mathrm)\{\s*)?(?:square |cubic |sq\.? ?)?"
    r"(?:units?|cm|mm|km|m|meters?|metres?|inch(?:es)?|in|feet|foot|ft|yards?|miles?|mph|degrees?|"
    r"cents?|dollars?|seconds?|sec|minutes?|min|hours?|hrs?|days?|weeks?|years?|pounds?|lbs?|kg|"
    r"grams?|ounces?|oz|liters?|litres?|gallons?|percent|points?|students?|people|ways?|times)"
    r"(?:\^\{?[23]\}?)?\}?\.?$",
    flags=re.IGNORECASE,
)


def normalize(ans: str) -> str:
    s = ans.strip()
    s = s.replace("\n", " ").replace("\\!", "").replace("\\,", "").replace("\\;", "")
    s = s.replace("\\:", "").replace("\\ ", " ").replace("~", " ")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\dbinom", "\\binom").replace("\\tbinom", "\\binom")
    s = s.replace("\\displaystyle", "").replace("\\limits", "")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\degree", "").replace("°", "")
    s = s.replace("\\le ", "\\leq ").replace("\\ge ", "\\geq ").replace("\\ne ", "\\neq ")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\infty", "INF").replace("\\infin", "INF").replace("∞", "INF")
    s = s.replace("\\pi", "π").replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = _UNIT_WORDS.sub("", s.strip())
    for name in _TEXT_WRAPPERS:
        s = _unwrap(s, name)
    s = s.strip().rstrip(".").strip()
    # "x = 5" or "k=3": keep the right-hand side when the left is a short variable name.
    if s.count("=") == 1:
        left, right = s.split("=")
        if len(left.strip()) <= 2 and right.strip():
            s = right
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    if re.fullmatch(r"-?\d+/\d+", s):
        a, b = s.split("/")
        s = f"\\frac{{{a}}}{{{b}}}" if not a.startswith("-") else f"-\\frac{{{a[1:]}}}{{{b}}}"
    s = re.sub(r"^\\frac\{-(\d+)\}\{(\d+)\}$", r"-\\frac{\1}{\2}", s)
    if re.fullmatch(r"-?\.\d+", s):
        s = s.replace(".", "0.", 1)
    if re.fullmatch(r"-?\d+\.\d+", s):
        s = s.rstrip("0").rstrip(".")
    if s.startswith("+"):
        s = s[1:]
    return s.lower() if re.fullmatch(r"[A-Za-z ]+", s or "") else s


_NUM = re.compile(r"^(-?)(?:(\d+(?:\.\d+)?)|\\frac\{(\d+)\}\{(\d+)\}|(\d+)\\frac\{(\d+)\}\{(\d+)\})$")


def to_number(s: str):
    """Exact Fraction for integers, decimals, simple and mixed fractions; None otherwise."""
    m = _NUM.match(s)
    if not m:
        return None
    sign = -1 if m.group(1) else 1
    try:
        if m.group(2) is not None:
            value = Fraction(m.group(2))
        elif m.group(3) is not None:
            if int(m.group(4)) == 0:
                return None
            value = Fraction(int(m.group(3)), int(m.group(4)))
        else:
            if int(m.group(7)) == 0:
                return None
            value = int(m.group(5)) + Fraction(int(m.group(6)), int(m.group(7)))
    except (ValueError, ZeroDivisionError):
        return None
    return sign * value


def _split_top(s: str):
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _simple_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    x, y = to_number(a), to_number(b)
    if x is not None and y is not None:
        if x == y:
            return True
        if x.denominator == 1 and y.denominator == 1:
            return False  # two different integers are never equal
        return abs(float(x) - float(y)) <= 1e-6 * max(1.0, abs(float(y)))
    return False


_verify = None


def _symbolic_equal(gold: str, pred: str) -> bool:
    global _verify
    if _verify is None:
        try:
            from math_verify import parse, verify

            _verify = (parse, verify)
        except Exception:  # library missing: symbolic answers fall back to string equality
            _verify = False
    if not _verify:
        return False
    parse, verify = _verify
    try:
        g = parse(f"${gold}$", parsing_timeout=2)
        p = parse(f"${pred}$", parsing_timeout=2)
        return bool(g) and bool(p) and bool(verify(g, p, timeout_seconds=2))
    except Exception:
        return False


def math_equal(pred: str, gold: str, symbolic: bool = True) -> bool:
    if pred is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if not a:
        return False
    if _simple_equal(a, b):
        return True
    na, nb = to_number(a), to_number(b)
    if na is not None and nb is not None:
        return False  # two plain numbers that differ: no symbolic rescue
    # Tuples, intervals and lists: same brackets, element-wise.
    if a[:1] in "([" and b[:1] in "([" and a[-1:] in ")]" and b[-1:] in ")]":
        if a[0] == b[0] and a[-1] == b[-1]:
            pa, pb = _split_top(a[1:-1]), _split_top(b[1:-1])
            if len(pa) == len(pb) and len(pa) > 1:
                if all(_simple_equal(x, y) for x, y in zip(pa, pb, strict=True)):
                    return True
    elif "," in a and "," in b:
        pa, pb = sorted(_split_top(a)), sorted(_split_top(b))
        if len(pa) == len(pb) and all(_simple_equal(x, y) for x, y in zip(pa, pb, strict=True)):
            return True
    if len(a) > 200 or len(pred) > 300:
        return False
    return _symbolic_equal(gold, pred) if symbolic else False


_LETTER = re.compile(r"^\(?([A-Ja-j])\)?[\.\):]?(?:\s|$)")


def mcq_equal(pred: str, gold: str) -> bool:
    if pred is None:
        return False
    s = pred.strip()
    for name in _TEXT_WRAPPERS:
        s = _unwrap(s, name)
    s = s.strip().strip("$").strip()
    m = _LETTER.match(s)
    return bool(m) and m.group(1).upper() == gold.strip().upper()


def numeric_equal(pred: str, gold: str) -> bool:
    if pred is None:
        return False
    a, b = to_number(normalize(pred)), to_number(normalize(gold))
    if a is None or b is None:
        return False
    if a == b:
        return True
    if a.denominator == 1 and b.denominator == 1:
        return False
    return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))


def grade(text: str, answer: str, kind: str, finished: bool, thinking: bool) -> dict:
    """Score one completion. kind: math | numeric | mcq."""
    final = final_segment(text, thinking)
    pred = last_boxed(final) if final is not None else None
    if pred is None:
        correct = False
    elif kind == "mcq":
        correct = mcq_equal(pred, answer)
    elif kind == "numeric":
        correct = numeric_equal(pred, answer)
    else:
        correct = math_equal(pred, answer)
    return dict(
        reward=1.0 if correct else 0.0,
        correct=bool(correct),
        parseable=pred is not None,
        capped=not finished,
        pred=None if pred is None else pred[:120],
    )


def outcome(result: dict) -> str:
    if result["correct"]:
        return "correct"
    if result["parseable"]:
        return "wrong"
    return "capped" if result["capped"] else "invalid"
