"""Why a body was missed when its test joins several ways in: the side no input took."""

import textwrap
from collections.abc import Sequence
from pathlib import Path

import pytest

from pyct.results.why import Reason, Walked
from tests.unit.results.test_why import module, why

# a condition as these tests write it: its line, its column and the side no input took
type At = tuple[int, int, bool]


def causes(
    tmp_path: Path, source: str, missed: set[int], *, failed: bool = False
) -> dict[int, At | Reason]:
    """Each missed line's cause, after one input that ran every other line of ``source`` and
    recorded no fork: the condition of a ``no fork`` cause, else the reason."""
    lines = range(1, len(textwrap.dedent(source).splitlines()) + 1)
    ran = frozenset(lines) - missed
    return causes_after(tmp_path, source, missed, [Walked(forks=(), failed=failed, lines=ran)])


def causes_after(
    tmp_path: Path, source: str, missed: set[int], walked: Sequence[Walked]
) -> dict[int, At | Reason]:
    """Each missed line's cause, as ``causes`` gives it, after the inputs in ``walked``. Every
    other line of ``source`` is covered."""
    file = module(tmp_path, source)
    lines = range(1, len(textwrap.dedent(source).splitlines()) + 1)
    covered = set(lines) - missed
    found: dict[int, At | Reason] = {}
    for entry in why(file, (missed, covered), walked):
        cause: At | Reason = entry.reason
        if entry.reason is Reason.NO_FORK:
            assert entry.condition is not None
            site = entry.condition.site
            cause = (site.line, site.col, entry.condition.side)
        found.update(dict.fromkeys(entry.lines, cause))
    return found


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
    assert causes(tmp_path, source, {3}) == {3: (2, 7, True)}


def test_a_test_that_raised_does_not_name_the_side_past_its_first_operand(tmp_path: Path) -> None:
    source = """\
    def f(s, a=False):
        if a or boom():
            s = "z"
        return s
    """

    assert causes(tmp_path, source, {3, 4}, failed=True)[3] == (2, 7, True)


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

    assert causes(tmp_path, source, {4}) == {4: (3, 11, True)}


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
    assert causes(tmp_path, source, {missed}) == {missed: (*test, True)}


# sources whose outer `if a or b` no input took, with another test inside it, and the body's lines
UNRUN_BODIES = {
    "an if of its own returns": (
        """\
        def f(s, a=False, b=False):
            if a or b:
                if s.startswith("["):
                    return 1
                return 2
            return 0
        """,
        {3, 4, 5},
    ),
    "both arms return": (
        """\
        def f(s, a=False, b=False):
            if a or b:
                if s:
                    return 2
                return 1
            return s
        """,
        {3, 4, 5},
    ),
    "an and inside": (
        """\
        def f(s, a=False, b=False):
            if a or b:
                if s.startswith("[") and s.endswith("]"):
                    return 1
                return 2
            return 0
        """,
        {3, 4, 5},
    ),
    "one arm falls through": (
        """\
        def f(s, a=False, b=False):
            if a or b:
                if s:
                    s = "z"
                else:
                    return 1
            return s
        """,
        {3, 4, 6},
    ),
    "one arm returns False": (
        """\
        def f(s, a=False, b=False):
            if a or b:
                if s.startswith("["):
                    s = s.strip("[")
                else:
                    return False
            return s
        """,
        {3, 4, 6},
    ),
}


@pytest.mark.parametrize(("source", "missed"), list(UNRUN_BODIES.values()), ids=list(UNRUN_BODIES))
def test_the_lines_of_an_unrun_body_name_its_test_not_one_inside_it(
    tmp_path: Path, source: str, missed: set[int]
) -> None:
    assert causes(tmp_path, source, missed) == dict.fromkeys(missed, (2, 7, True))


def test_an_untaken_if_inside_a_body_that_ran_is_named(tmp_path: Path) -> None:
    source = """\
    def f(s, a=True, b=False, c=False, d=False):
        if a or b:
            if c or d:
                s = "z"
        return s
    """

    assert causes(tmp_path, source, {4}) == {4: (3, 11, True)}


# sources and, for each missed line, the condition today's answers name and keep naming
KEPT = {
    "one if": (
        """\
        def f(s, a=False):
            if a:
                s = "z"
            return s
        """,
        {3: (2, 7, True)},
    ),
    "an if with arms inside": (
        """\
        def f(s, a=False):
            if a:
                if s:
                    s = "z"
                else:
                    return 1
            return s
        """,
        dict.fromkeys((3, 4, 6), (2, 7, True)),
    ),
    "an and both ran": (
        """\
        def f(s, a=True, b=True):
            if a and b:
                return 1
            return 0
        """,
        {4: (2, 7, False)},
    ),
    "an and that falls to the rest": (
        """\
        def f(s, a=True, b=True):
            if a and b:
                return 1
            s = "z"
            return s
        """,
        dict.fromkeys((4, 5), (2, 7, False)),
    ),
    "a truth test after": (
        """\
        def f(s, a=False, b=False):
            if a or b:
                return 1
            return [not a, not b]
        """,
        {3: (2, 7, True)},
    ),
    "a ternary after": (
        """\
        def f(s, a=False, b=False):
            if a or b:
                return 5
            return s if s else 1
        """,
        {3: (2, 7, True)},
    ),
    "three tests": (
        """\
        def f(s, a=False, b=False, c=False):
            if a or b or c:
                return 1
            return 0
        """,
        {3: (2, 7, True)},
    ),
}


@pytest.mark.parametrize(("source", "expected"), list(KEPT.values()), ids=list(KEPT))
def test_an_answer_that_was_right_stays(
    tmp_path: Path, source: str, expected: dict[int, At]
) -> None:
    assert causes(tmp_path, source, set(expected)) == expected


def test_a_body_missed_by_an_input_that_failed_later_names_its_test(tmp_path: Path) -> None:
    source = """\
    def f(s, a=False, b=False):
        if a or b:
            return 1
        return int(s)
    """

    assert causes(tmp_path, source, {3}, failed=True) == {3: (2, 7, True)}


# sources with an earlier, separate `if`, and the condition each missed line names: its own
# `if`'s, never the other's
SEPARATE = {
    "two ifs": (
        """\
        def f(s, a=False, c=False, d=False):
            if a:
                s = "x"
            if c or d:
                s = "y"
            return s
        """,
        {3: (2, 7, True), 5: (4, 7, True)},
    ),
    "an else before": (
        """\
        def f(s, a=False, b=False, c=False, d=False):
            if a or b:
                s = "x"
            else:
                s = "w"
            if c or d:
                if s:
                    return 1
                return 2
            return s
        """,
        {3: (2, 7, True), 7: (6, 7, True), 8: (6, 7, True), 9: (6, 7, True)},
    ),
    "a loop before": (
        """\
        def f(xs, a=False, c=False, d=False):
            for x in xs:
                if a:
                    x = 1
            if c or d:
                return 1
            return 0
        """,
        {4: (3, 11, True), 6: (5, 7, True)},
    ),
    # a test written on one line proves no side of its own by the lines that ran
    "one-line tests before": (
        """\
        def f(s, a=False, b=False):
            y = 1 if s else 2
            t = [c for c in s if a or b]
            if a or b: s = "z"
            if a or b:
                s = "q"
            return s, y, t
        """,
        {6: (5, 7, True)},
    ),
}


@pytest.mark.parametrize(("source", "expected"), list(SEPARATE.values()), ids=list(SEPARATE))
def test_a_body_names_its_own_if_not_an_earlier_one(
    tmp_path: Path, source: str, expected: dict[int, At]
) -> None:
    assert causes(tmp_path, source, set(expected)) == expected


def test_a_crash_after_an_untaken_if_ends_the_lines_past_it(tmp_path: Path) -> None:
    source = """\
    def f(s, a=False):
        if a:
            s = "x"
        y = int(s)
        return y
    """

    assert causes(tmp_path, source, {3, 5}, failed=True) == {
        3: (2, 7, True),
        5: Reason.ENDED_BEFORE,
    }


def test_a_side_of_a_reached_test_is_named_before_a_test_no_input_reached(tmp_path: Path) -> None:
    source = """\
    def f(s, a):
        y = 1 if a else 2
        if s:
            return 3
        return y
    """
    file = module(tmp_path, source)
    # the input ran line 2, did not end and went no further: only the ternary's test was reached
    walked = [Walked(forks=(), failed=False, lines=frozenset({2}))]

    entries = why(file, ({3, 4, 5}, {1, 2}), walked)

    body = next(entry for entry in entries if 4 in entry.lines)
    assert body.condition is not None
    assert body.condition.site.line == 2
