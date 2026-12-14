"""A check on an int's text, written on the int: cvc5 held against Python."""

import time
from collections.abc import Callable

import pytest

from pyct.core.foundation.branch import Branch, Expression, Fact, Site
from pyct.solver.answer import Sat, Unsat
from pyct.solver.cvc5 import solve
from pyct.solver.declared import Leaves
from tests.unit.solver.agreement import needs_cvc5
from tests.unit.solver.test_render import render

SITE = Site("m.py", 9, 11)
TEXT: Expression = ["str", "n"]


def _check(head: str, suffix: str | None = None) -> Expression:
    """``n``'s text under a check: ``isdigit``, ``isint`` or ``endswith`` of a suffix."""
    return [head, TEXT] if suffix is None else [head, TEXT, repr(suffix)]


def _fork(expression: Expression, *, taken: bool = True) -> Branch:
    return Branch(expression=expression, taken=taken, site=SITE)


@pytest.mark.parametrize(
    "check",
    [_check("isdigit"), _check("isint"), _check("endswith", "7"), _check("endswith", "07")],
    ids=["isdigit", "isint", "endswith 7", "endswith 07"],
)
def test_a_check_on_an_int_s_text_is_written_on_the_int(check: Expression) -> None:
    text = render((_fork(check),), {"n": int})

    assert "str." not in text
    assert "re." not in text


def _reads_as_int(text: str) -> bool:
    try:
        int(text)
    except ValueError:
        return False
    return True


# each check on n's text, with what Python says of the text it reads
_CHECKS: dict[str, tuple[Expression, Callable[[str], bool]]] = {
    "isdigit": (_check("isdigit"), str.isdigit),
    "isint": (_check("isint"), _reads_as_int),
    **{
        f"endswith {suffix}": (_check("endswith", suffix), lambda text, k=suffix: text.endswith(k))
        for suffix in ("7", "07", "0", "00", "70")
    },
}

# n held to each: both signs, a digit that is the suffix, zero, and numbers that hold it inside
_HELD = (-107, -70, -7, 0, 7, 10, 70, 107)


@needs_cvc5
@pytest.mark.parametrize("name", list(_CHECKS))
def test_a_turned_check_answers_as_python_does(name: str) -> None:
    check, python = _CHECKS[name]

    for held in _HELD:
        for taken in (True, False):
            forks = (_fork(["==", "n", held]), _fork(check, taken=taken))
            answer = solve(forks, {"n": int}, 10.0)

            holds = python(str(held))
            assert isinstance(answer, Sat if holds == taken else Unsat), (held, taken, answer)


@pytest.mark.parametrize(
    ("check", "kinds"),
    [
        (_check("endswith", "-7"), {"n": int}),
        (["endswith", TEXT, "'7'", 0], {"n": int}),
        (["endswith", TEXT, ["()", "'7'", "'8'"]], {"n": int}),
        (["isdigit", ["str", "b"]], {"b": bool}),
        (["isdigit", ["str", ["+", "n", 1]]], {"n": int}),
        (_check("startswith", "7"), {"n": int}),
    ],
    ids=["minus", "start", "tuple", "bool", "term", "startswith"],
)
def test_a_check_it_does_not_turn_is_left_as_it_is(
    check: Expression, kinds: dict[str, type]
) -> None:
    from pyct.solver.int_texts import on_ints

    path = (_fork(check),)

    turned = on_ints(path, Leaves(kinds, {}).kind)

    assert turned[0].expression is check


@needs_cvc5
def test_the_stand_in_ask_for_a_suffix_is_answered_in_time() -> None:
    # about 0.1 s on a quiet Mac; before the check was written on n, cvc5 ran past 10 s
    link = Fact(["==", "s", TEXT], True, SITE)
    forks = (
        link,
        _fork(_check("isdigit")),
        _fork(_check("isint")),
        _fork([">", "n", 10**30]),
        _fork(_check("endswith", "7")),
    )

    started = time.monotonic()
    answer = solve(forks, {"s": str, "n": int}, 10.0)

    assert isinstance(answer, Sat), answer
    assert time.monotonic() - started < 10.0
    n, s = answer.model["n"], answer.model["s"]
    assert isinstance(n, int)
    assert n > 10**30
    assert s == str(n)
    assert s.endswith("7")
