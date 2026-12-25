"""Why a body was missed when its test joins several ways in: the side no input took."""

import textwrap
from pathlib import Path

import pytest

from pyct.core.foundation.branch import Site
from pyct.results.why import Condition, Reason, Walked
from tests.unit.results.test_why import module, why


def named(tmp_path: Path, source: str, missed: int) -> Condition | None:
    """The condition named for the line ``missed``, after one input that ran every other line
    of ``source`` it could and recorded no fork."""
    file = module(tmp_path, source)
    lines = range(1, len(textwrap.dedent(source).splitlines()) + 1)
    covered = frozenset(lines) - {missed}
    walked = [Walked(forks=(), failed=False, lines=covered)]

    (entry,) = why(file, ({missed}, set(covered)), walked)

    assert entry.reason is Reason.NO_FORK, entry
    return entry.condition


def true_side(tmp_path: Path, line: int, col: int) -> Condition:
    return Condition(site=Site(file=str(tmp_path / "m.py"), line=line, col=col), side=True)


# each body falls through to the line after its `if`, so a run of that line shows neither side
FALL_THROUGH = {
    "two tests": """\
        def f(s, a=False, b=False):
            if a or b:
                s = "z"
            return s
        """,
    "three tests": """\
        def f(s, a=False, b=False, c=False):
            if a or b or c:
                s = "z"
            return s
        """,
    "a body of pass": """\
        def f(s, a=False, b=False):
            if a or b:
                pass
            return s
        """,
}


@pytest.mark.parametrize("source", list(FALL_THROUGH.values()), ids=list(FALL_THROUGH))
def test_a_body_that_falls_through_names_the_side_no_input_took(
    tmp_path: Path, source: str
) -> None:
    assert named(tmp_path, source, 3) == true_side(tmp_path, 2, 7)


def test_a_test_that_raised_does_not_name_the_side_past_its_first_operand(tmp_path: Path) -> None:
    source = """\
    def f(s, a=False):
        if a or boom():
            s = "z"
        return s
    """
    file = module(tmp_path, source)
    walked = [Walked(forks=(), failed=True, lines=frozenset({2}))]

    entries = why(file, ({3, 4}, {1, 2}), walked)

    body = next(entry for entry in entries if 3 in entry.lines)
    assert body.condition == true_side(tmp_path, 2, 7)


def test_a_test_that_raised_into_a_handler_does_not_name_the_side_it_took(tmp_path: Path) -> None:
    source = """\
    def f(s, a=False):
        try:
            if a or boom():
                s = "z"
        except ValueError:
            s = "e"
        return s
    """

    assert named(tmp_path, source, 4) == true_side(tmp_path, 3, 11)


# a source, the line of its untaken body, and the line and column of that body's own test
LOOPS_AND_MATCHES = {
    "for": (
        """\
        def f(s, a=False, b=False):
            for c in s:
                if a or b:
                    return c
                s = c
            return s
        """,
        4,
        (3, 11),
    ),
    "while": (
        """\
        def f(s, a=False, b=False):
            while a or b:
                s = "z"
                break
            return s
        """,
        3,
        (2, 10),
    ),
    "match of values": (
        """\
        def f(s, k=9):
            match k:
                case 1 | 2:
                    s = "z"
            return s
        """,
        4,
        (3, 13),
    ),
    "match of captures": (
        """\
        def f(s, k=9):
            match k:
                case (x, 1) | (1, x):
                    s = x
            return s
        """,
        4,
        (3, 13),
    ),
    # a capture a closure reads is stored in a cell
    "match bound to a cell": (
        """\
        def f(s, k=9):
            match k:
                case 1 | 2 as x:
                    s = lambda: x
            return s
        """,
        4,
        (3, 13),
    ),
}


@pytest.mark.parametrize(
    ("source", "missed", "test"), list(LOOPS_AND_MATCHES.values()), ids=list(LOOPS_AND_MATCHES)
)
def test_an_untaken_body_in_a_loop_or_a_match_names_its_own_test(
    tmp_path: Path, source: str, missed: int, test: tuple[int, int]
) -> None:
    assert named(tmp_path, source, missed) == true_side(tmp_path, *test)
