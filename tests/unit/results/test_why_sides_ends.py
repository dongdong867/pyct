"""Why a line was missed when an input ended or stopped before it, past a test that shows
neither side."""

from pathlib import Path

import pytest

from pyct.results.why import Reason
from tests.unit.results.test_why_sides import At, causes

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
    "a generator left at its yield": (
        """\
        def f(s, a=False, b=True):
            if a or b:
                yield 1
            yield 2
        """,
        False,
        {4: Reason.SUSPENDED},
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
