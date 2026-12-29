"""Why a line was missed, searched back from it through the code no input ran: the sides each
input recorded say which tests ran and which way they went."""

from pathlib import Path

import pytest

from pyct.results.why import Reason
from tests.unit.results.test_why_sides import At, causes

# sources, the call of each input, and each missed line's cause
SEARCHED_BACK: dict[str, tuple[str, list[str], dict[int, At | Reason]]] = {
    "one input returned and another crashed in an or body": (
        """\
        def f(raw, cached=False, force=False):
            with contextlib.nullcontext():
                if cached or force:
                    value = int(raw)
                    return value
            return 0
        """,
        ["f('1', cached=True)", "f('q', force=True)"],
        {6: (3, 21, False)},
    ),
    "a crash after a loop that skipped every row, the second part taken": (
        """\
        def f(rows, dry=False, force=False):
            sent = 0
            for row in rows:
                with contextlib.nullcontext():
                    if dry or force:
                        continue
                sent += 1
            return 100 // (len(rows) - 3) + sent
        """,
        ["f([1, 2, 3], force=True)"],
        {7: (5, 22, False)},
    ),
    "a crash after a loop that skipped every row, the first part taken": (
        """\
        def f(rows, dry=False, force=False):
            sent = 0
            for row in rows:
                with contextlib.nullcontext():
                    if dry or force:
                        continue
                sent += 1
            return 100 // (len(rows) - 3) + sent
        """,
        ["f([1, 2, 3], dry=True)"],
        {7: (5, 15, False)},
    ),
    "an error handled in the guard's body, the first part taken": (
        """\
        def f(cached=False, force=False):
            with contextlib.nullcontext():
                if cached or force:
                    try:
                        n = {}['z']
                    except KeyError:
                        n = 0
                    return n
            return None
        """,
        ["f(cached=True)"],
        {9: (3, 11, False)},
    ),
    "an error handled in the guard's body, the second part taken": (
        """\
        def f(cached=False, force=False):
            with contextlib.nullcontext():
                if cached or force:
                    try:
                        n = {}['z']
                    except KeyError:
                        n = 0
                    return n
            return None
        """,
        ["f(force=True)"],
        {9: (3, 21, False)},
    ),
    "one test, one input returned and another crashed": (
        """\
        def f(s, cached=True):
            with contextlib.nullcontext():
                if cached:
                    return int(s)
            return 0
        """,
        ["f('1')", "f('q')"],
        {5: (3, 11, False)},
    ),
    "a raise the caller caught": (
        """\
        def f(x):
            y = {}['z']
            if x > 0:
                return y
            return 0
        """,
        ["caught(f, 5)"],
        dict.fromkeys((3, 4, 5), Reason.ENDED_BEFORE),
    ),
    "a test in a finally block": (
        """\
        def f(x):
            try:
                int('q')
            finally:
                if x < 0:
                    raise KeyError
            return x
        """,
        ["f(5)"],
        {6: (5, 11, True), 7: Reason.ENDED_BEFORE},
    ),
    # 3.14 writes the any() out in place, with tests of its own at the statement's column
    "an any() that was never true": (
        """\
        def f(d):
            if any(d for _ in (1,)):
                return 1
            return 0
        """,
        ["f(False)"],
        {3: (2, 7, True)},
    ),
    # the test Python compiles on what a `with`'s exit returned is no condition of the source
    "a crash inside a with": (
        """\
        def f(n):
            with LOCK:
                n = int("q")
            return n
        """,
        ["f(1)"],
        dict.fromkeys((4,), Reason.ENDED_BEFORE),
    ),
    "a crash inside an async with": (
        """\
        async def f(n):
            async with LOCK:
                n = int("q")
            return n
        """,
        ["asyncio.run(f(1))"],
        dict.fromkeys((4,), Reason.ENDED_BEFORE),
    ),
    "a crash inside a with, before an if": (
        """\
        def f(n):
            with LOCK:
                int("q")
            if n:
                return 1
            return 2
        """,
        ["f(1)"],
        dict.fromkeys((4, 5, 6), Reason.ENDED_BEFORE),
    ),
    "a crash inside a with, past a test in it": (
        """\
        def f(u, a):
            with LOCK:
                if u or a:
                    int("q")
            return 1
        """,
        ["f(True, False)"],
        {5: (3, 11, False)},
    ),
    "a crash an exit would not suppress": (
        """\
        def f(k):
            with contextlib.suppress(KeyError):
                return {}[k]
            return None
        """,
        ["f([])"],
        dict.fromkeys((4,), Reason.ENDED_BEFORE),
    ),
    "no raise for an exit to suppress": (
        """\
        def f(k):
            with contextlib.suppress(KeyError):
                return k
            return None
        """,
        ["f(1)"],
        {4: Reason.HANDLER},
    ),
    "a raise the caller caught, before a test": (
        """\
        def f(a):
            y = {}["z"]
            if a > 0:
                return y
            return 0
        """,
        ["caught(f, 1)"],
        dict.fromkeys((3, 4, 5), Reason.ENDED_BEFORE),
    ),
    "a raise a with suppressed, in a test": (
        """\
        def f(s):
            with contextlib.suppress(ValueError):
                if int(s) and s:
                    return 1
                else:
                    return 2
            return 0
        """,
        ["f('q')"],
        dict.fromkeys((4, 6), Reason.ENDED_BEFORE),
    ),
    "a plain and": (
        """\
        def f(a, b):
            if a and b:
                return 1
            return 0
        """,
        ["f(True, False)"],
        {3: (2, 13, True)},
    ),
    "a plain or": (
        """\
        def f(a, b):
            if a or b:
                return 1
            return 0
        """,
        ["f(False, False)"],
        {3: (2, 7, True)},
    ),
    "a return inside async with": (
        """\
        async def f(s, cache):
            async with LOCK:
                if cache:
                    return s
            return 0
        """,
        ["asyncio.run(f('q', 'h'))"],
        {5: (3, 11, False)},
    ),
}


@pytest.mark.parametrize(
    ("source", "calls", "expected"), list(SEARCHED_BACK.values()), ids=list(SEARCHED_BACK)
)
def test_a_search_back_from_a_missed_line_names_what_stops_it(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    source: str,
    calls: list[str],
    expected: dict[int, At | Reason],
) -> None:
    assert causes(tmp_path, source, set(expected), *calls) == expected
    # no line was left with no cause, which the analysis logs
    assert caplog.messages == []


MIXED = """\
def f(a, b, c):
    if (a or not b) and c:
        return 1
    return 0
"""

# the inputs of one run, and the part of `(a or not b) and c` none took the needed side of
MIXES = {
    "neither side of the or": (["f(False, True, True)"], (2, 8, True)),
    "the first part held, then c did not": (["f(True, True, False)"], (2, 24, True)),
    "the not held, then c did not": (["f(False, False, False)"], (2, 24, True)),
    "c seen only false, the or failing once": (
        ["f(False, True, True)", "f(True, False, False)"],
        (2, 24, True),
    ),
}


@pytest.mark.parametrize(("calls", "side"), list(MIXES.values()), ids=list(MIXES))
def test_a_mixed_and_or_not_names_the_part_no_input_took_the_needed_side_of(
    tmp_path: Path, calls: list[str], side: At
) -> None:
    assert causes(tmp_path, MIXED, {3}, *calls) == {3: side}
