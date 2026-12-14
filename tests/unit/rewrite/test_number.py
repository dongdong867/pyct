"""A reply's number form, a new integer with a condition on it and the parameters built from it,
is read from the reply and refused, with its reason, when it breaks the form."""

import pytest

from pyct.intercept.model_code import Refused
from pyct.rewrite.number import NumberRewrite, number_code, number_in

FILE = "<rewrite m:2:7>"


def coded(
    text: str,
    parameters: tuple[str, ...] = ("s", "t"),
    holders: tuple[str, ...] = (),
    objects: tuple[str, ...] = (),
) -> NumberRewrite | Refused:
    reply = number_in(text)
    assert reply is not None
    return number_code(reply, parameters, FILE, holders, objects)


def test_a_number_condition_that_reads_a_parameter_is_refused() -> None:
    made = coded("n: int\nn > len(s)\ns = str(n)")

    assert made == Refused("a rewrite may not read s")


@pytest.mark.parametrize(
    ("text", "parameters", "holders", "objects", "reason"),
    [
        ("n: int\nn > 5\nx = str(n)", ("s",), (), (), "x is no parameter"),
        ("n: int\nn > 5\nn = str(n)", ("s",), (), (), "the build assigns the number n"),
        ("n: int\nn > 5\ns = str(n)\ns = str(n + 1)", ("s",), (), (), "s is built twice"),
        ("n: int\nn > 5\ns = 'a'", ("s",), (), (), "the build of s reads no n"),
        ("n: int\nn > 5\ns = str(n) + t", ("s", "t"), (), (), "a build may not read t"),
        (
            "n: int\nn > 5\norder = str(n)",
            ("order",),
            (),
            ("order",),
            "a rewrite may not build order, which is an object",
        ),
        (
            "n: int\nn > 5\norder = str(n)",
            ("order",),
            ("order",),
            (),
            "a rewrite may not build order, which holds an object",
        ),
        (
            "len: int\nlen > 5\ns = str(len)",
            ("s",),
            (),
            (),
            "a rewrite may not name its number len",
        ),
        ("n: int\ns = str(n)", ("s",), (), (), "the reply holds no condition on n"),
        (
            "n: int\nn > 5\nn < 9\ns = str(n)",
            ("s",),
            (),
            (),
            "the reply holds more than one condition on n",
        ),
    ],
    ids=[
        "build of no parameter",
        "build of the number",
        "build of one parameter twice",
        "build reading no number",
        "build reading a parameter",
        "build of an object",
        "build of a holder of an object",
        "number named len",
        "no condition",
        "two conditions",
    ],
)
def test_a_number_form_outside_the_form_is_refused(
    text: str,
    parameters: tuple[str, ...],
    holders: tuple[str, ...],
    objects: tuple[str, ...],
    reason: str,
) -> None:
    assert coded(text, parameters, holders, objects) == Refused(reason)
