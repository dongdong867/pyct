"""How a program holds the size of a string leaf in an answer."""

import sys
from collections.abc import Iterator

import pytest

from pyct.core.foundation.branch import Branch, Expression, Fact, Site
from pyct.solver.answer_size import MOST_ITEMS
from tests.unit.solver.test_render import render

SITE = Site("m.py", 9, 11)
CAP = f"(assert (<= (str.len |arg.s|) {MOST_ITEMS}))"
TIED = ["==", "s", ["str", "n"]]


def _linked(link: Expression = TIED) -> tuple[Fact | Branch, ...]:
    return (Fact(link, True, SITE), Branch(["==", "t", "'a'"], True, SITE))


@pytest.fixture
def unlimited() -> Iterator[None]:
    """Python's limit on the digits of an int's text lifted, and restored after."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(0)
    yield
    sys.set_int_max_str_digits(limit)


def test_a_string_tied_to_an_int_s_text_is_held_through_the_int() -> None:
    text = render(_linked(), {"s": str, "n": int, "t": str})

    lines = text.splitlines()
    most = "1" + "0" * sys.get_int_max_str_digits()
    assert f"(assert (< (abs |arg.n|) {most}))" in lines
    assert CAP not in lines


def test_a_string_not_tied_to_an_int_keeps_the_length_cap() -> None:
    text = render(_linked(), {"s": str, "n": int, "t": str})

    assert f"(assert (<= (str.len |arg.t|) {MOST_ITEMS}))" in text.splitlines()
    assert CAP in render(_linked(["==", "s", "'a'"]), {"s": str, "n": int, "t": str}).splitlines()


@pytest.mark.usefixtures("unlimited")
def test_a_lifted_int_text_limit_keeps_the_length_cap() -> None:
    text = render(_linked(), {"s": str, "n": int, "t": str})

    assert CAP in text.splitlines()
    assert "(abs |arg.n|)" not in text
