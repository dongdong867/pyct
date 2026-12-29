"""One key for a test and the side an input took at it, the same for the code as written and as
pyct runs it through the import hook."""

import dis
import functools
import importlib
import sys
import types
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from pyct.execution.execute import ExecutionContext, execute
from pyct.intercept.hook import Interception, intercepting
from pyct.results.test_sides import CodeSides, Side

OPERATIONS = """\
def has(x, c):
    if x in c:
        return 1
    return 0


def lacks(x, c):
    if x not in c:
        return 1
    return 0


def not_has(x, c):
    if not x in c:
        return 1
    return 0


def is_true(x):
    if x is True:
        return 1
    return 0


def is_not_none(x):
    if x is not None:
        return 1
    return 0


def read(x, k):
    if x[k]:
        return 1
    return 0


def some(xs):
    if any(v > 0 for v in xs):
        return 1
    return 0


def every(xs):
    if all(v > 0 for v in xs):
        return 1
    return 0


def both(xs, flag):
    return 1 if any(v > 0 for v in xs) and flag else 0


def closing(x, c):
    try:
        pass
    finally:
        if x in c:
            x = 2
    return x


def closing_some(xs):
    try:
        pass
    finally:
        if any(v > 0 for v in xs):
            xs = []
    return xs
"""

MEMBERS = [("a", "abc"), ("z", "abc")]
CASES: dict[str, list[tuple[object, ...]]] = {
    "has": MEMBERS,
    "lacks": MEMBERS,
    "not_has": MEMBERS,
    "is_true": [(True,), (1,)],
    "is_not_none": [(0,), (None,)],
    "read": [([1, 0], 0), ([1, 0], 1)],
    "some": [([1],), ([0],)],
    "every": [([1],), ([0],)],
    "both": [([1], True), ([1], False), ([0], True)],
}


@pytest.fixture
def module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The file of a module, pycksides, on the import path, not imported when the test ends."""
    path = tmp_path / "pycksides.py"
    path.write_text(OPERATIONS)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield path
    sys.modules.pop("pycksides", None)


def as_written(path: Path) -> types.ModuleType:
    """The module compiled from its source as it is."""
    plain = types.ModuleType("as_written")
    exec(compile(path.read_text(), str(path), "exec"), plain.__dict__)
    return plain


def as_hooked(path: Path) -> types.ModuleType:
    """The module imported through the interception hook."""
    with intercepting(Interception(module=path.stem, cache=path.parent / "cache")):
        return importlib.import_module(path.stem)


def taken(
    module: types.ModuleType, path: Path, name: str, args: Sequence[object]
) -> frozenset[Side]:
    """The sides one call of the module's function took, on values pyct does not track."""
    call = functools.partial(getattr(module, name), *args)
    result = execute(ExecutionContext(fn=call, file=str(path)), {})
    assert result.failure is None
    return result.reach.sides


def of_line(sides: frozenset[Side], line: int) -> set[tuple[int, int, bool]]:
    """Each side taken on ``line``: its column, its test's number from the last, and the way."""
    return {(s.test.col, s.test.from_end, s.jumped) for s in sides if s.test.line == line}


@pytest.mark.parametrize("name", CASES)
def test_the_hooked_code_records_the_sides_the_source_takes(module: Path, name: str) -> None:
    plain, hooked = as_written(module), as_hooked(module)
    assert "__pyct_in__" in hooked.has.__code__.co_names
    line = getattr(plain, name).__code__.co_firstlineno + 1

    seen: list[set[tuple[int, int, bool]]] = []
    for args in CASES[name]:
        written = taken(plain, module, name, args)
        ran = taken(hooked, module, name, args)

        # from Python 3.14 the source's code holds an `any` or `all`'s own tests in this
        # function, before the statement's last one, which both codes number 0
        lasts = {each for each in of_line(written, line) if each[1] == 0}
        assert {each for each in of_line(ran, line) if each[1] == 0} == lasts
        assert of_line(ran, line) <= of_line(written, line)
        seen.append(lasts)

    # the two calls of a case are told apart by the sides they took
    assert seen[0] and seen[0] != seen[-1]


@pytest.mark.parametrize(
    ("name", "args", "written_out"),
    [("closing", ("a", "abc"), False), ("closing_some", ([1],), True)],
)
def test_a_finally_body_s_record_says_whether_both_codes_hold_as_many_tests(
    module: Path, name: str, args: tuple[object, ...], written_out: bool
) -> None:
    plain, hooked = as_written(module), as_hooked(module)
    line = getattr(plain, name).__code__.co_firstlineno + 4

    def counts(module_run: types.ModuleType) -> set[int]:
        """The tests at each place the function's own code took a side at, on the `if`'s line."""
        sides = taken(module_run, module, name, args)
        return {s.test.at_place for s in sides if (s.test.function, s.test.line) == (name, line)}

    written, ran = counts(plain), counts(hooked)

    # from Python 3.14 the source's code writes the `any` out in each copy of the body, so the
    # numbers no longer name the same tests, and the count at the place says so
    differs = written_out and sys.version_info >= (3, 14)
    assert ran == {2}
    assert (written != ran) == differs


def test_an_event_at_no_test_is_no_side() -> None:
    def never_ends(x: int) -> int:
        return 1 if x else 0

    # an `async for`'s end gives a BRANCH event at an instruction that tests nothing
    code = never_ends.__code__

    assert CodeSides(code, dis.get_instructions(code)).side(0, 4) is None
