"""Why a line was missed when an input ended or stopped before it, past a test that shows
neither side."""

from pathlib import Path

import pytest

from pyct.results.why import Reason, Walked
from tests.unit.results.test_why_sides import At, causes, causes_after

# sources where an input took side b of `a or b` and ended inside the body or past it, whether it
# failed, and each missed line's cause
ENDED_IN_A_BODY = {
    "a failure": (
        """\
        def f(s, a=False, b=True):
            if a or b:
                int(s)
            return 1
        """,
        True,
        {4: Reason.ENDED_BEFORE},
    ),
    "a failure past an untaken if": (
        """\
        def f(s, a=False, b=True):
            if a:
                s = "x"
            if a or b:
                int(s)
            return 1
        """,
        True,
        {3: (2, 7, True), 6: Reason.ENDED_BEFORE},
    ),
    "a raise a handler caught": (
        """\
        def f(s, a=False, b=True):
            try:
                if a or b:
                    int(s)
                return 1
            except ValueError:
                s = "e"
            return s
        """,
        False,
        {5: Reason.ENDED_BEFORE},
    ),
}


@pytest.mark.parametrize(
    ("source", "failed", "expected"), list(ENDED_IN_A_BODY.values()), ids=list(ENDED_IN_A_BODY)
)
def test_an_end_is_named_before_a_side_the_run_does_not_show_untaken(
    tmp_path: Path, source: str, failed: bool, expected: dict[int, At | Reason]
) -> None:
    assert causes(tmp_path, source, set(expected), failed=failed) == expected


def test_a_test_that_raised_does_not_leave_the_side_an_input_took_as_the_last_resort(
    tmp_path: Path,
) -> None:
    source = """\
    def f(s, a=False):
        if a:
            s = "x"
        if boom():
            s = "z"
        return s
    """

    # `boom` raised in its test and a caller caught it, so the input did not fail: a False is
    # the side it took, and True is named
    assert causes(tmp_path, source, {3, 5, 6})[6] == (2, 7, True)


# `async with` puts an await on its own line, which its exit runs again as the input returns
RETURNED_IN_A_WITH = {
    "a value": """\
        async def f(key, cache=None, force=False):
            async with LOCK:
                if cache or force:
                    return cache
            return await get(key)
        """,
    "an await": """\
        async def f(key, cache=None, force=False):
            async with LOCK:
                if cache or force:
                    return await get(cache)
            return await get(key)
        """,
}


@pytest.mark.parametrize("source", list(RETURNED_IN_A_WITH.values()), ids=list(RETURNED_IN_A_WITH))
def test_an_input_that_returned_is_not_suspended_at_an_await_it_passed(
    tmp_path: Path, source: str
) -> None:
    assert causes(tmp_path, source, {5}) == {5: (3, 11, False)}


# sources where an input was left at a yield or an await, and the cause of each line it had yet
# to reach
LEFT_AT_A_YIELD = {
    # the loop ended at once: its await is the last one on the way to its body
    "an empty async for": (
        """\
        async def f(s):
            async for r in none():
                s = r
            return s
        """,
        {3: Reason.SUSPENDED},
    ),
    # one input, many frames: the leaf stopped at line 3, the frames above it at line 6
    "a recursive generator left in its leaf": (
        """\
        def f(t):
            if not isinstance(t, list):
                yield t
                return
            for c in t:
                yield from f(c)
            yield "end"
        """,
        {4: Reason.SUSPENDED, 7: (5, 13, False)},
    ),
}


@pytest.mark.parametrize(
    ("source", "expected"), list(LEFT_AT_A_YIELD.values()), ids=list(LEFT_AT_A_YIELD)
)
def test_an_input_left_on_the_way_to_a_line_is_suspended(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    source: str,
    expected: dict[int, At | Reason],
) -> None:
    assert causes(tmp_path, source, set(expected)) == expected
    # no line was left with no cause, which the analysis logs
    assert caplog.messages == []


# sources where an error was raised and caught, in a `try` that ends before the test of a guard
# the inputs then left by, and the line past the guard with the guard's side no input took
CAUGHT_BEFORE_A_GUARD = {
    "in the same loop": (
        """\
        def f(rows, dry=True, force=False):
            sent = 0
            for x in rows:
                try:
                    n = int(x)
                except ValueError:
                    continue
                with contextlib.nullcontext():
                    if dry or force:
                        continue
                sent += 1
            return sent
        """,
        11,
        (9, 15, False),
    ),
    "earlier in the function": (
        """\
        def f(s, cached=True, force=False):
            try:
                n = int(s)
            except ValueError:
                n = 0
            with contextlib.nullcontext():
                if cached or force:
                    return n
            return None
        """,
        9,
        (7, 11, False),
    ),
}


@pytest.mark.parametrize(
    ("source", "missed", "side"),
    list(CAUGHT_BEFORE_A_GUARD.values()),
    ids=list(CAUGHT_BEFORE_A_GUARD),
)
def test_an_error_caught_by_a_try_that_ends_before_a_test_does_not_hide_its_side(
    tmp_path: Path, source: str, missed: int, side: At
) -> None:
    assert causes(tmp_path, source, {missed}) == {missed: side}


def test_an_error_raised_past_a_test_ends_the_lines_after_it(tmp_path: Path) -> None:
    # the `try` starts before the test, so its handler is entered from either side of it
    source = """\
    def f(rows, a=False, b=True):
        for x in rows:
            try:
                x = x.strip()
                if a or b:
                    int(x)
                if x:
                    return 1
            except ValueError:
                continue
        return 0
    """

    assert causes(tmp_path, source, {7, 8}) == dict.fromkeys((7, 8), Reason.ENDED_BEFORE)


def ran(*lines: int, failed: bool = False) -> Walked:
    """An input that ran ``lines`` and recorded no fork."""
    return Walked(forks=(), failed=failed, lines=frozenset(lines))


# sources where one input passed a guard's test and left by it, another ended, and the line past
# the guard with the guard's side no input took
ONE_WENT_ON = {
    "another caught an error in a try around the test": (
        """\
        def f(rows, dry=True, force=False):
            sent = 0
            for x in rows:
                try:
                    n = int(x)
                    with contextlib.nullcontext():
                        if dry or force:
                            continue
                    sent += n
                except ValueError:
                    continue
            return sent
        """,
        [ran(2, 3, 4, 5, 6, 7, 8, 12), ran(2, 3, 4, 5, 6, 7, 8, 10, 11, 12)],
        9,
        (7, 19, False),
    ),
    "another failed past the test": (
        """\
        def f(rows, dry=True, force=False):
            sent = 0
            for x in rows:
                with contextlib.nullcontext():
                    if dry or force:
                        continue
                sent += 1
            return 100 // (len(rows) - 3) + sent
        """,
        [ran(2, 3, 4, 5, 6, 8), ran(2, 3, 4, 5, 6, 8, failed=True)],
        7,
        (5, 15, False),
    ),
}


@pytest.mark.parametrize(
    ("source", "walked", "missed", "side"), list(ONE_WENT_ON.values()), ids=list(ONE_WENT_ON)
)
def test_an_input_that_ended_does_not_hide_a_side_another_went_past(
    tmp_path: Path, source: str, walked: list[Walked], missed: int, side: At
) -> None:
    assert causes_after(tmp_path, source, {missed}, walked) == {missed: side}


def test_a_line_every_input_failed_before_is_ended_before(tmp_path: Path) -> None:
    source = """\
    def f(s, a=False, b=True):
        if s:
            s = s.strip()
        if a or b:
            int(s)
        return 1
    """
    walked = [ran(2, 3, 4, 5, failed=True), ran(2, 4, 5, failed=True)]

    assert causes_after(tmp_path, source, {6}, walked) == {6: Reason.ENDED_BEFORE}
