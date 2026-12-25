"""Each head render writes says the type of its value, so a head above it picks its operator."""

import pytest

from pyct.core.foundation.branch import Expression
from pyct.solver.cases import CASES, PADDINGS
from pyct.solver.checks import CHECKS
from pyct.solver.heads import (
    BOUNDED,
    FORMS,
    OPERATORS,
    POSITIONED,
    RESULTS,
    STRING_ORDERS,
    TO_DECLARE,
)
from pyct.solver.list_kinds import SPLIT_HEADS
from pyct.solver.recased import RECASED
from pyct.solver.splits import SPLITS
from tests.unit.solver.test_render import fork, render


def test_every_head_render_writes_says_what_type_its_value_is() -> None:
    written = {head for head, _ in OPERATORS} | {head for head, _ in FORMS}
    written |= {head for head, _ in BOUNDED}
    written |= set(POSITIONED) | set(STRING_ORDERS)
    # a split's list is typed by the lists (list_kinds), a partition's tuple here
    written |= set(CHECKS) | (set(SPLITS) - SPLIT_HEADS) | set(TO_DECLARE)

    # a head with no entry cannot say whether a `+` or an order above it is on strings, and a
    # wrong guess is a program cvc5 refuses, which stops the run on `solver failed`
    assert written - set(RESULTS) == set()


# a term each head builds, grouped by the type of its value in Python: `+` builds an int from
# ints, a float from floats and a str from strs
INT_TERMS: list[Expression] = [
    ["+", "x", 1],
    ["-", "x", 1],
    ["*", "x", 2],
    ["**", "x", 2],
    ["abs", "x"],
    ["//", "x", 2],
    ["%", "x", 2],
    ["find", "s", "'a'"],
    ["rfind", "s", "'a'"],
    ["index", "s", "'a'"],
    ["rindex", "s", "'a'"],
    ["count", "s", "'a'"],
    ["nextword", "s", 0],
    ["wordend", "s", "x"],
    ["lastword", "s"],
    ["wordstart", "s", 2],
    ["len", "s"],
    # a str literal of two characters repeated x times: how many characters it holds
    ["characters", 2, "x"],
    ["ord", "s"],
    *([head, "f"] for head in ("floor", "ceil", "trunc", "round")),
    ["int", "s"],
    ["int", "f"],
    ["int", ["<", "x", 1]],
    # the bit operations, with a constant and on two ints
    ["&", "x", 6],
    ["|", "x", "n"],
    ["^", 3, "x"],
    ["~", "x"],
    ["<<", "x", 2],
    [">>", "x", 1],
]
FLOAT_TERMS: list[Expression] = [
    ["+", "f", 1.5],
    ["-", "f", 1.5],
    ["-", "f"],
    ["*", "f", 2.0],
    ["/", "f", 2.0],
    ["abs", "f"],
    ["//", "f", 2.5],
    ["%", "f", 2.5],
    ["float", "x"],
    ["float", "s"],
    # the `math` functions, on a float or an int, which each reads as a double
    ["sqrt", "f"],
    ["fabs", "x"],
    ["copysign", "f", -1],
]
# a tuple of prefixes, which only a search reads
TUPLE_TERMS: list[Expression] = [["()", "'a'", "t"]]
# a range's arguments, which only a membership reads
RANGE_TERMS: list[Expression] = [["range", 0, "n", 2]]
STR_TERMS: list[Expression] = [
    ["+", "s", "'a'"],
    ["[]", "s", 0],
    ["[:]", "s", 1, None],
    ["replace", "s", "'a'", "'b'"],
    ["removeprefix", "s", "'a'"],
    ["removesuffix", "s", "'a'"],
    ["chr", "x"],
    ["str", "x"],
    *([head, "s"] for head in (*CASES, *RECASED)),
    ["copies", "'ab'", "x"],
    *([head, "s", 3] for head in PADDINGS),
]
BOOL_TERMS: list[Expression] = [[op, "x", 1] for op in ("<", "<=", ">", ">=", "==", "!=")] + [
    ["in", "'a'", "s"],
    ["not in", "'a'", "s"],
    ["in", "x", RANGE_TERMS[0]],
    ["not in", 3, RANGE_TERMS[0]],
    ["startswith", "s", "'a'"],
    ["endswith", "s", "'a'"],
    ["startswith", "s", TUPLE_TERMS[0]],
    ["endswith", "s", TUPLE_TERMS[0], "n"],
    ["is_integer", "f"],
    ["isfinite", "f"],
    ["isnan", "f"],
    ["isinf", "x"],
    ["isclose", "f", "x", 1e-09, 0.0],
    ["not", ["<", "x", 1]],
    ["isint", "s"],
    ["isfloat", "s"],
    *([op, ["<", "x", 1], ["<", "n", 1]] for op in ("&", "|", "^")),
    *([head, "s"] for head in CHECKS),
]
# a split builds a list, which no order reads; each piece of it is a str
LIST_TERMS: list[Expression] = [[head, "s", "','"] for head in sorted(set(SPLITS) - SPLIT_HEADS)]
TYPED_LEAVES: dict[str, type] = {"x": int, "n": int, "f": float, "g": float, "s": str, "t": str}


def _head(term: Expression) -> str:
    assert isinstance(term, list) and isinstance(term[0], str), term
    return term[0]


def _ids(terms: list[Expression]) -> list[str]:
    """A test id per term: its head, and how many operands it has, so `-` reads apart."""
    return [f"{_head(term)}/{len(term) - 1}" for term in terms if isinstance(term, list)]


def _asserted(text: str) -> str:
    """The fork's assertion, the last a one-fork program holds, after any a definition makes."""
    return [line for line in text.splitlines() if line.startswith("(assert ")][-1]


def test_every_head_in_the_table_has_a_term_of_its_type_here() -> None:
    terms = (
        INT_TERMS + FLOAT_TERMS + STR_TERMS + BOOL_TERMS + LIST_TERMS + TUPLE_TERMS + RANGE_TERMS
    )
    assert {_head(term) for term in terms} == set(RESULTS)


@pytest.mark.parametrize("term", INT_TERMS, ids=_ids(INT_TERMS))
def test_a_head_that_builds_an_int_is_ordered_as_an_int(term: Expression) -> None:
    text = render((fork(["<", term, "n"], taken=True),), TYPED_LEAVES)

    assert _asserted(text).startswith("(assert (< ")


@pytest.mark.parametrize("term", FLOAT_TERMS, ids=_ids(FLOAT_TERMS))
def test_a_head_that_builds_a_float_is_ordered_as_a_float(term: Expression) -> None:
    text = render((fork(["<", term, "g"], taken=True),), TYPED_LEAVES)

    assert _asserted(text).startswith("(assert (fp.lt ")


@pytest.mark.parametrize("term", STR_TERMS, ids=_ids(STR_TERMS))
def test_a_head_that_builds_a_str_is_ordered_as_a_str(term: Expression) -> None:
    text = render((fork(["<", term, "t"], taken=True),), TYPED_LEAVES)

    assert _asserted(text).startswith("(assert (str.< ")
