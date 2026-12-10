"""Final-answer extraction and grading for real datasets (math, numeric, multiple choice).

The grader sees the model's final segment, the reference answer and, optionally, the question
(used only to tell whether a comma-separated answer is an ordered list).
Order of checks for math: exact match after normalisation, exact numeric equality, element-wise
tuple/interval/list comparison, then (only for symbolic answers) the math-verify library when it
is importable. Every arm is graded by the same function.

grade-3 changes relative to grade-2:
- numbers compare exactly (grade-2 accepted any two values within 1e-6 relative, so 1/2008 matched
  1/2007); a decimal counts for a fraction only as its correct rounding to 6+ places;
- a unit is stripped only as a trailing \\text{unit} or a separate trailing word, never a variable
  (2m^2 is no longer 2) and never the closing brace of an enclosing group (\\frac{1}{4m} stays intact);
- "x = 5" keeps the right-hand side only for a single-variable left side (x>=5 no longer equals x<=5),
  and a reference that is an equation with an expression on its left (4x^2-17x+4 = 0) never matches
  a bare expression; a prediction written as an equation ("(p, q) = (1, -19)", "25 + 8 = 33") is
  still checked by math-verify, which compares its right side. Known leniency kept from grade-2:
  math-verify accepts GS for the reference GR=GS (a name-like left side cannot be told apart from
  a named quantity such as \\cos\\beta = ...);
- comma lists whose question asks for an order ("from greatest to least", "in increasing order")
  are compared in order;
- an empty reference never matches (grade-2 raised IndexError), and huge integers no longer
  overflow a float.
"""

import re
from fractions import Fraction

VERSION = "acg-real-grade-3"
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


_UNIT_LIST = (
    r"units?|cm|mm|km|meters?|metres?|inch(?:es)?|in|feet|foot|ft|yards?|miles?|mph|degrees?|"
    r"cents?|dollars?|seconds?|sec|minutes?|min|hours?|hrs?|days?|weeks?|years?|pounds?|lbs?|kg|"
    r"grams?|ounces?|oz|liters?|litres?|gallons?|percent|points?|students?|people|ways?|times"
)
_UNIT = r"(?:square |cubic |sq\.? ?)?(?:" + _UNIT_LIST + r"|m)"  # "m" (metre) only where it cannot be a variable
_UNIT_NO_M = r"(?:square |cubic |sq\.? ?)?(?:" + _UNIT_LIST + r")"
_POWER = r"(?:\^\{?[23]\}?)?"
# A trailing \text{ cm}^2 whose whole content is a unit: removes the wrapper with its own braces only.
_TEXT_UNIT = re.compile(
    r"(?<=[\d\}\)])\s*\\(?:text|mathrm|mbox|textrm)\{\s*" + _UNIT + _POWER + r"\s*\.?\s*\}" + _POWER + r"\.?$",
    flags=re.IGNORECASE,
)
# A trailing unit word after a number: separated by white space ("7000 dollars", "5 m"), or attached when it
# has two or more letters ("12cm"). A single attached letter is a variable (2m^2), never a unit.
_WORD_UNIT = re.compile(
    r"(?<=[\d\}\)])(?:\s+" + _UNIT + r"|" + _UNIT_NO_M + r")" + _POWER + r"\.?$",
    flags=re.IGNORECASE,
)
_VARIABLE = re.compile(r"[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?'?")
_SHORT_NAME = re.compile(r"[A-Za-z]{1,2}\d?")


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
    s = _TEXT_UNIT.sub("", s.strip())
    for name in _TEXT_WRAPPERS:
        s = _unwrap(s, name)
    s = _WORD_UNIT.sub("", s.strip())
    s = s.strip().rstrip(".").strip()
    # "x = 5", "k=3", "AB = 4": keep the right-hand side when the left is a single variable, or a short
    # name (a segment) and the right is a plain number. "x>=5" or "GR=GS" stay as they are.
    if s.count("=") == 1:
        left, right = (part.strip() for part in s.split("="))
        if right and (_VARIABLE.fullmatch(left) or (_SHORT_NAME.fullmatch(left) and to_number(normalize(right)) is not None)):
            return normalize(right)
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


_DECIMAL = re.compile(r"-?\d+\.(\d+)")


def _places(s: str):
    """Number of decimal places when s is a decimal literal (normalised form), else None."""
    m = _DECIMAL.fullmatch(s)
    return len(m.group(1)) if m else None


def _numbers_equal(a: str, b: str, x: Fraction, y: Fraction) -> bool:
    """a: normalised prediction with exact value x; b: normalised reference with exact value y.

    Exact equality, plus one rounding case: a prediction written as a decimal with at least 6 places
    (math-verify's float precision) counts for a fractional reference when it is a correct rounding
    of it (0.333333 for 1/3; 0.0129 for 11/850 does not count). No float arithmetic.
    """
    if x == y:
        return True
    pa, pb = _places(a), _places(b)
    if pa is not None and pb is None and pa >= 6 and y.denominator != 1:
        return 2 * abs(x - y) * 10**pa <= 1
    return False


def _simple_equal(a: str, b: str) -> bool:
    if a == b:
        return True
    x, y = to_number(a), to_number(b)
    return x is not None and y is not None and _numbers_equal(a, b, x, y)


_ORDER_WORDS = re.compile(
    r"\b(?:increasing|decreasing|ascending|descending|alphabetical|numerical|chronological|reverse) order\b"
    r"|\bfrom (?:the )?(?:least|greatest|smallest|largest|lowest|highest|most|fewest|shortest|longest|"
    r"youngest|oldest|earliest|latest|biggest|first|left|top)\b"
    r"|\bin (?:this|that|the same|the given|the following) order\b|\bin order\b|\brespectively\b",
    flags=re.IGNORECASE,
)


def ordered_list_question(question) -> bool:
    """True when the question asks for its comma-separated answer in a particular order."""
    return bool(question) and _ORDER_WORDS.search(question) is not None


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


def _is_relation(s: str) -> bool:
    """Normalised s is an equation whose left side is an expression (4x^2-17x+4=0, x+y=5, x>=5) rather
    than a name for the asked quantity (x, a_n, S_{10}, f(2), \\cos\\beta, AB)."""
    if s.count("=") != 1:
        return False
    core = re.sub(r"_\{[^{}]*\}|_\w|\([^()]*\)|[{}]", "", s.split("=")[0])
    return re.search(r"[\d+\-*/^<>!]", core) is not None


def _element_equal(x: str, y: str, symbolic: bool) -> bool:
    """One element of a list: x from the prediction, y from the reference (both normalised)."""
    if _simple_equal(x, y):
        return True
    if not symbolic or (to_number(x) is not None and to_number(y) is not None) or len(x) > 200:
        return False
    return _symbolic_equal(y, x)


def math_equal(pred: str, gold: str, symbolic: bool = True, ordered: bool = False) -> bool:
    """ordered: compare unbracketed comma lists element by element in order (else as multisets)."""
    if pred is None or gold is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if not a or not b:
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
        pa, pb = _split_top(a), _split_top(b)
        if ordered:  # in order, element by element; the set-based symbolic check below must not rescue it
            return len(pa) == len(pb) and all(_element_equal(x, y, symbolic) for x, y in zip(pa, pb, strict=True))
        pa, pb = sorted(pa), sorted(pb)
        if len(pa) == len(pb) and all(_simple_equal(x, y) for x, y in zip(pa, pb, strict=True)):
            return True
    if len(a) > 200 or len(pred) > 300:
        return False
    if _is_relation(b) and not _is_relation(a):
        return False  # reference 4x^2-17x+4=0, prediction "4, 1/4": math-verify would compare one side only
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
    if pred is None or gold is None:
        return False
    a, b = normalize(pred), normalize(gold)
    x, y = to_number(a), to_number(b)
    if x is None or y is None:
        return False
    return _numbers_equal(a, b, x, y)


def grade(text: str, answer: str, kind: str, finished: bool, thinking: bool, question=None) -> dict:
    """Score one completion. kind: math | numeric | mcq. question: used only for list order."""
    final = final_segment(text, thinking)
    pred = last_boxed(final) if final is not None else None
    if pred is None:
        correct = False
    elif kind == "mcq":
        correct = mcq_equal(pred, answer)
    elif kind == "numeric":
        correct = numeric_equal(pred, answer)
    else:
        correct = math_equal(pred, answer, ordered=ordered_list_question(question))
    return dict(
        reward=1.0 if correct else 0.0,
        correct=bool(correct),
        parseable=pred is not None,
        capped=not finished,
        pred=pred,
    )


def outcome(result: dict) -> str:
    if result["correct"]:
        return "correct"
    if result["parseable"]:
        return "wrong"
    return "capped" if result["capped"] else "invalid"
