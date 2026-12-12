"""Grader cases for the real-data pipeline (grade-3), including every false match found in grade-2."""

import importlib.util

import pytest

from acg_rl.real.grade import grade, math_equal, normalize, numeric_equal, ordered_list_question

HAS_VERIFY = importlib.util.find_spec("math_verify") is not None


def boxed(answer):
    return f"so the answer is \\boxed{{{answer}}}"


@pytest.mark.parametrize(
    "pred, gold",
    [
        ("\\frac{1}{2008}", "\\frac{1}{2007}"),
        ("999/1000", "1000/1001"),
        ("365.2422", "365.2425"),
        ("-1", "-\\frac{2010012}{2010013}"),
        ("0", "\\frac{1}{2062300}"),
        ("4045", "4044\\frac{2022}{2023}"),
        ("0.33", "\\frac{1}{3}"),
        ("0.3333", "\\frac{1}{3}"),
        ("0.0129", "\\frac{11}{850}"),
        ("\\frac{1}{3}", "0.33"),
        ("0.49", "0.5"),
        ("\\frac{49}{100}", "0.5"),
        ("1000001", "1000000.5"),
    ],
)
def test_close_but_different_numbers_are_wrong(pred, gold):
    assert not math_equal(pred, gold)


@pytest.mark.parametrize(
    "pred, gold",
    [
        ("0.5", "\\frac{1}{2}"),
        ("\\frac{2}{4}", "\\frac12"),
        ("18.00", "18"),
        ("2,000", "2000"),
        ("0.333333", "\\frac{1}{3}"),
        ("-\\frac{3}{4}", "-0.75"),
        ("1\\frac{1}{2}", "\\frac{3}{2}"),
    ],
)
def test_equal_numbers_and_correct_roundings_are_right(pred, gold):
    assert math_equal(pred, gold)


def test_huge_integers_do_not_overflow():
    assert not math_equal("1" * 400, "\\frac{1}{3}")
    assert not numeric_equal("9" * 400, "2.5")
    assert math_equal("1" * 400, "1" * 400)


def test_empty_reference_never_matches_and_never_crashes():
    assert not math_equal("(1,2)", "")
    assert not math_equal("[0, 1)", "")
    result = grade(boxed("(1,2)"), "", "math", True, False)
    assert result["correct"] is False and result["parseable"] is True


@pytest.mark.parametrize(
    "pred, gold, same",
    [
        ("2", "2m^2", False),
        ("4\\sqrt{3}", "4\\sqrt{3}m^2", False),
        ("\\text{7000 dollars}", "7000", True),
        ("5\\text{ cm}^2", "5", True),
        ("5 cm", "5", True),
        ("12cm", "12", True),
        ("15 m", "15", True),
        ("15\\text{ m}", "15", True),
        ("3 \\text{ hours}", "3", True),
    ],
)
def test_units(pred, gold, same):
    assert math_equal(pred, gold) is same


def test_unit_stripping_never_breaks_braces():
    assert normalize("\\frac{1}{4m}") == "\\frac{1}{4m}"
    assert normalize("\\frac{1}{4cm}") == "\\frac{1}{4cm}"
    assert normalize("2m^2") == "2m^2"


def test_equation_answers():
    assert math_equal("5", "x=5")
    assert math_equal("x = 5", "5")
    assert math_equal("5", "AB = 5")
    assert normalize("y = 2x+3") == "2x+3"
    assert normalize("x>=5") != normalize("x<=5")
    assert normalize("GR=GS") == "GR=GS"


@pytest.mark.skipif(not HAS_VERIFY, reason="math_verify not installed")
def test_relations_are_not_rescued_symbolically():
    assert not math_equal("x>=5", "x<=5")
    assert not math_equal("4, \\frac{1}{4}", "4x^2-17x+4 = 0")
    assert not math_equal("x = 4 \\text{ or } x = \\frac{1}{4}", "4x^2-17x+4 = 0")
    assert not math_equal("5", "x+y=5")


@pytest.mark.skipif(not HAS_VERIFY, reason="math_verify not installed")
@pytest.mark.parametrize(
    "pred, gold",
    [
        ("(p, q) = (1, -19)", "(1,-19)"),
        ("(h, k) = (-7, 3)", "(-7, 3)"),
        ("25 + 8 = 33", "33"),
        ("\\frac{B}{A} = \\frac{1}{2}", "\\frac{1}{2}"),
        ("\\sin 30^\\circ = \\frac{1}{2}", "\\frac{1}{2}"),
        ("x^2", "f(x)=x^2"),
        ("-\\cos^2 \\alpha", "\\cos \\beta = -\\cos^2 \\alpha"),
        ("55", "S_{10} = 55"),
    ],
)
def test_answers_written_as_equations_still_match(pred, gold):
    assert math_equal(pred, gold)


GREATEST = "List Trisha's five test scores from the greatest to the least, separated by commas."
POPULAR = "List the names of the choices from most popular to least popular, separated by commas."
ALL = "Find all the real solutions. Enter all the solutions, separated by commas."


def test_order_detection():
    assert ordered_list_question(GREATEST)
    assert ordered_list_question(POPULAR)
    assert ordered_list_question("List your answers in increasing order separated by commas.")
    assert not ordered_list_question(ALL)
    assert not ordered_list_question(None)


def test_ordered_lists_compare_in_order():
    gold = "89, 88, 85, 73, 70"
    assert not grade(boxed("89, 85, 88, 73, 70"), gold, "math", True, False, question=GREATEST)["correct"]
    assert grade(boxed("89, 88, 85, 73, 70"), gold, "math", True, False, question=GREATEST)["correct"]
    gold = "\\text{Softball, Kickball, Picnic}"
    assert not grade(boxed("\\text{Softball, Picnic, Kickball}"), gold, "math", True, False, question=POPULAR)["correct"]
    assert grade(boxed("\\text{Softball, Kickball, Picnic}"), gold, "math", True, False, question=POPULAR)["correct"]


def test_unordered_lists_accept_permutations():
    assert grade(boxed("2, -2"), "-2, 2", "math", True, False, question=ALL)["correct"]
    assert grade(boxed("89, 85, 88, 73, 70"), "89, 88, 85, 73, 70", "math", True, False)["correct"]


@pytest.mark.skipif(not HAS_VERIFY, reason="math_verify not installed")
def test_ordered_list_elements_compare_symbolically():
    assert math_equal("\\sqrt{2}+2, 1", "2+\\sqrt{2}, 1", ordered=True)
    assert not math_equal("1, \\sqrt{2}+2", "2+\\sqrt{2}, 1", ordered=True)


def test_numeric_kind():
    assert numeric_equal("18.00", "18")
    assert numeric_equal("1/2", "0.5")
    assert not numeric_equal("18.5", "18")
    assert grade(boxed("\\text{7000 dollars}"), "7000", "numeric", True, False)["correct"]


def test_unfinished_or_unboxed():
    assert grade("no box here", "5", "math", False, False)["capped"] is True
    assert grade("no box here", "5", "math", True, False)["parseable"] is False
