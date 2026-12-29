"""Why a line was missed when an input ended or stopped before it."""

from pathlib import Path

import pytest

from pyct.results.why import Reason
from tests.unit.results.test_why_sides import At, causes

# sources where an input took side b of `a or b` and ended inside the body or past it, its call,
# and each missed line's cause
ENDED_IN_A_BODY = {
    "a failure": (
        """\
        def f(s, a=False, b=True):
            if a or b:
                int(s)
            return 1
        """,
        "f('q')",
        {4: (2, 12, False)},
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
        "f('q')",
        {3: (2, 7, True), 6: (4, 12, False)},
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
        "f('q')",
        {5: (3, 16, False)},
    ),
}


@pytest.mark.parametrize(
    ("source", "call", "expected"), list(ENDED_IN_A_BODY.values()), ids=list(ENDED_IN_A_BODY)
)
def test_a_side_no_input_took_is_named_before_the_end_past_it(
    tmp_path: Path, source: str, call: str, expected: dict[int, At | Reason]
) -> None:
    assert causes(tmp_path, source, set(expected), call) == expected


def test_a_test_that_raised_ends_the_lines_past_it_whatever_an_earlier_if_took(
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

    # `boom` raised in its test and a caller caught it: `a`'s true side leads to the return only
    # through that test, which ran, so it is not what kept the line from running
    found = causes(tmp_path, source, {3, 5, 6}, "caught(f, 's')")

    assert found == {3: (2, 7, True), 5: Reason.ENDED_BEFORE, 6: Reason.ENDED_BEFORE}


# `async with` puts an await on its own line, which its exit runs again as the input returns
RETURNED_IN_A_WITH = {
    "a value": (
        """\
        async def f(key, cache=None, force=False):
            async with LOCK:
                if cache or force:
                    return cache
            return await get(key)
        """,
        "asyncio.run(f('k', cache='c'))",
    ),
    "an await": (
        """\
        async def f(key, cache=None, force=False):
            async with LOCK:
                if cache or force:
                    return await get(cache)
            return await get(key)
        """,
        "asyncio.run(f('k', cache='c'))",
    ),
}


@pytest.mark.parametrize(
    ("source", "call"), list(RETURNED_IN_A_WITH.values()), ids=list(RETURNED_IN_A_WITH)
)
def test_an_input_that_returned_is_not_suspended_at_an_await_it_passed(
    tmp_path: Path, source: str, call: str
) -> None:
    assert causes(tmp_path, source, {5}, call) == {5: (3, 11, False)}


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
        "asyncio.run(f('q'))",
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
        "next(f([1]))",
        {4: Reason.SUSPENDED, 7: (5, 13, False)},
    ),
}


@pytest.mark.parametrize(
    ("source", "call", "expected"), list(LEFT_AT_A_YIELD.values()), ids=list(LEFT_AT_A_YIELD)
)
def test_an_input_left_on_the_way_to_a_line_is_suspended(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    source: str,
    call: str,
    expected: dict[int, At | Reason],
) -> None:
    assert causes(tmp_path, source, set(expected), call) == expected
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
        "f(['q', '1'])",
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
        "f('1')",
        9,
        (7, 11, False),
    ),
}


@pytest.mark.parametrize(
    ("source", "call", "missed", "side"),
    list(CAUGHT_BEFORE_A_GUARD.values()),
    ids=list(CAUGHT_BEFORE_A_GUARD),
)
def test_an_error_caught_by_a_try_that_ends_before_a_test_does_not_hide_its_side(
    tmp_path: Path, source: str, call: str, missed: int, side: At
) -> None:
    assert causes(tmp_path, source, {missed}, call) == {missed: side}


def test_an_error_raised_past_a_test_names_the_side_that_goes_around_it(tmp_path: Path) -> None:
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

    found = causes(tmp_path, source, {7, 8}, "f(['q'])")

    # with `b` false the loop would pass `int(x)`, which raised, and reach the lines
    assert found == dict.fromkeys((7, 8), (5, 20, False))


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
        ["f(['1'])", "f(['q'])"],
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
        ["f([1, 2])", "f([1, 2, 3])"],
        7,
        (5, 15, False),
    ),
}


@pytest.mark.parametrize(
    ("source", "calls", "missed", "side"), list(ONE_WENT_ON.values()), ids=list(ONE_WENT_ON)
)
def test_an_input_that_ended_does_not_hide_a_side_another_went_past(
    tmp_path: Path, source: str, calls: list[str], missed: int, side: At
) -> None:
    assert causes(tmp_path, source, {missed}, *calls) == {missed: side}


def test_a_line_past_a_body_every_input_failed_in_names_the_side_around_it(tmp_path: Path) -> None:
    source = """\
    def f(s, a=False, b=True):
        if s:
            s = s.strip()
        if a or b:
            int(s)
        return 1
    """

    assert causes(tmp_path, source, {6}, "f('q')", "f('')") == {6: (4, 12, False)}
