"""execute keeps what the call reached beyond its lines: the functions it entered, with their
lines and branches, and the way each branch went."""

import os
import textwrap
from collections.abc import Callable, Mapping

from pyct.core.foundation.branch import Branch, Fact, FormulaDrop, LossRun, PieceRun, Site
from pyct.execution.execute import ExecutionContext, execute

SOURCE = """\
def helper(x):
    if x > 5:
        return 1
    return 0


def target(x):
    if x < 10:
        x = helper(x)
    return x


def other(x):
    if x:
        return 2
    return 3
"""


def loaded(name: str) -> Callable[..., object]:
    """A function of ``SOURCE``, compiled under a file name of its own."""
    namespace: dict[str, object] = {}
    exec(compile(SOURCE, "<reach>", "exec"), namespace)
    function = namespace[name]
    assert callable(function)
    return function


class Heard:
    """A watch that keeps the functions the call entered and the ways it went, in order, apart
    from the lines, forks, facts, downgrades and bounds it was told."""

    def __init__(self) -> None:
        self.reached: list[tuple[object, ...]] = []
        self.rest: list[object] = []

    def fork(self, branch: Branch) -> None:
        self.rest.append(branch)

    def fact(self, fact: Fact) -> None:
        self.rest.append(fact)

    def line(self, number: int) -> None:
        self.rest.append(number)

    def downgrade(self, name: str, site: Site, count: int) -> None:
        self.rest.append((name, site, count))

    def bound(self, note: str) -> None:
        self.rest.append(note)

    def entered(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None:
        self.reached.append(("entered", min(lines - {1, 7}), dict(branches)))

    def went(self, line: int, to: int) -> None:
        self.reached.append(("went", line, to))

    def piece(self, run: PieceRun) -> None:
        self.rest.append(run)

    def loss(self, run: LossRun) -> None:
        self.rest.append(run)

    def drop(self, drop: FormulaDrop) -> None:
        self.rest.append(drop)

    def called_line(self, file: str, number: int) -> None:
        self.reached.append(("called line", file, number))

    def called_entered(self, file: str, lines: frozenset[int]) -> None:
        self.reached.append(("called entered", file, lines))


def test_execute_keeps_the_functions_the_call_entered_and_the_ways_it_went() -> None:
    result = execute(ExecutionContext(fn=loaded("target"), file="<reach>"), {"x": 3})

    reach = result.reach
    assert {2, 3, 4, 8, 9, 10} <= reach.function_lines
    assert reach.function_lines.isdisjoint({14, 15, 16})
    assert reach.branches == {2: {3, 4}, 8: {9, 10}}
    assert reach.went == {(8, 9), (2, 4)}


def test_execute_keeps_no_function_the_call_did_not_enter() -> None:
    result = execute(ExecutionContext(fn=loaded("target"), file="<reach>"), {"x": 11})

    reach = result.reach
    assert {8, 9, 10} <= reach.function_lines
    assert reach.function_lines.isdisjoint({2, 3, 4})
    assert reach.branches == {8: {9, 10}}
    assert reach.went == {(8, 10)}


def test_execute_tells_the_watch_each_function_entered_and_each_way_once() -> None:
    heard = Heard()

    execute(ExecutionContext(fn=loaded("target"), file="<reach>"), {"x": 3}, watch=heard)
    execute(ExecutionContext(fn=loaded("target"), file="<reach>"), {"x": 3}, watch=heard)

    once = [
        ("entered", 8, {8: {9, 10}}),
        ("went", 8, 9),
        ("entered", 2, {2: {3, 4}}),
        ("went", 2, 4),
    ]
    assert heard.reached == once + once


# a package of two files, the target's and a helper's, compiled under names of their own
PACKAGE = os.path.join(os.sep, "reach_package")
HELPER_FILE = os.path.join(PACKAGE, "helper.py")
CALLER_FILE = os.path.join(PACKAGE, "caller.py")
# a file outside the package, beside the standard library's own
OUTSIDE_FILE = os.path.join(os.path.dirname(textwrap.__file__), "reach_outside.py")

HELPER = """\
def helper(x):
    if x > 5:
        return 1
    return 0
"""

OUTSIDE = """\
def outside(x):
    return x + 1
"""

CALLER = """\
def caller(x):
    x = outside(x)
    x = dedent(str(x))
    return helper(int(x))
"""


def caller() -> Callable[..., object]:
    """The caller of ``CALLER``, which calls the package's helper, a function outside the
    package, and the standard library's ``textwrap.dedent``."""
    namespace: dict[str, object] = {"dedent": textwrap.dedent}
    for source, file in ((HELPER, HELPER_FILE), (OUTSIDE, OUTSIDE_FILE), (CALLER, CALLER_FILE)):
        exec(compile(source, file, "exec"), namespace)
    function = namespace["caller"]
    assert callable(function)
    return function


def test_a_called_function_s_lines_are_kept_by_its_file() -> None:
    # Given a caller in a package that calls a helper in another file of that package
    heard = Heard()
    context = ExecutionContext(fn=caller(), file=CALLER_FILE, called=True, package=(PACKAGE,))

    # When it runs with the called switch on
    result = execute(context, {"x": 6}, watch=heard)

    # Then the helper's lines and the lines of the function entered are kept under its file
    assert result.called == {HELPER_FILE: frozenset({2, 3})}
    assert set(result.called_entered) == {HELPER_FILE}
    assert {1, 2, 3, 4} <= result.called_entered[HELPER_FILE]
    assert ("called line", HELPER_FILE, 2) in heard.reached
    assert ("called line", HELPER_FILE, 3) in heard.reached
    assert ("called entered", HELPER_FILE, result.called_entered[HELPER_FILE]) in heard.reached
    # and the caller's own lines are those a call without the switch reaches
    plain = execute(ExecutionContext(fn=caller(), file=CALLER_FILE), {"x": 6})
    assert result.lines == plain.lines == {2, 3, 4}


def test_no_called_lines_without_the_switch() -> None:
    # Given the same caller and its package, with the called switch off
    context = ExecutionContext(fn=caller(), file=CALLER_FILE, package=(PACKAGE,))

    # When it runs
    result = execute(context, {"x": 6})

    # Then no line of another file is kept
    assert result.called == {}
    assert result.called_entered == {}


def test_code_outside_the_package_keeps_no_called_line() -> None:
    # Given a caller that also calls a function outside its package and the standard library
    context = ExecutionContext(fn=caller(), file=CALLER_FILE, called=True, package=(PACKAGE,))

    # When it runs with the called switch on
    result = execute(context, {"x": 6})

    # Then only the package's helper's file is kept
    assert set(result.called) == {HELPER_FILE}
    assert set(result.called_entered) == {HELPER_FILE}
