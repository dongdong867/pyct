"""execute keeps what the call reached beyond its lines: the functions it entered, with their
lines and branches, and the way each branch went."""

from collections.abc import Callable, Mapping

from pyct.core.foundation.branch import Branch, Fact, LossRun, Site, VersionDrop
from pyct.execution.execute import ExecutionContext, ExecutionResult, execute
from pyct.results.test_sides import Side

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
        self.sides: list[Side] = []

    def fork(self, branch: Branch) -> None:
        self.rest.append(branch)

    def fact(self, fact: Fact) -> None:
        self.rest.append(fact)

    def line(self, number: int) -> None:
        self.rest.append(number)

    def downgrade(
        self, name: str, site: Site, count: int, changed: tuple[int, ...], not_plain: bool
    ) -> None:
        self.rest.append((name, site, count))

    def bound(self, note: str) -> None:
        self.rest.append(note)

    def entered(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None:
        self.reached.append(("entered", min(lines - {1, 7}), dict(branches)))

    def went(self, line: int, to: int) -> None:
        self.reached.append(("went", line, to))

    def side(self, side: Side) -> None:
        self.sides.append(side)

    def loss(self, run: LossRun) -> None:
        self.rest.append(run)

    def drop(self, drop: VersionDrop) -> None:
        self.rest.append(drop)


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


SIDES = """\
def loop(xs):
    total = 0
    for x in xs:
        if x:
            total += 1
    return total


def chain(a, b, c):
    if a < b < c:
        return 1
    return 0


def cleanup(x, fail):
    try:
        if fail:
            raise ValueError
    finally:
        if x:
            x = 2
    return x


def crash(x):
    if x:
        x = 1 // 0
    return x
"""


def run_sides(name: str, args: dict[str, object], watch: Heard | None = None) -> ExecutionResult:
    namespace: dict[str, object] = {}
    exec(compile(SIDES, "<sides>", "exec"), namespace)
    function = namespace[name]
    assert callable(function)
    return execute(ExecutionContext(fn=function, file="<sides>"), args, watch=watch)


def sides_at(result: ExecutionResult, line: int) -> set[tuple[int, int, bool]]:
    """Each side taken on ``line``: its test's number from the last, the tests there, the way."""
    return {
        (s.test.from_end, s.test.at_place, s.jumped)
        for s in result.reach.sides
        if s.test.line == line
    }


def test_a_loop_keeps_both_sides_of_its_tests_once_however_often_it_runs() -> None:
    heard = Heard()

    result = run_sides("loop", {"xs": [1, 0, 1, 0]}, heard)

    # the `for` hands an item on and jumps once none is left; the `if` jumps past for a false one
    assert {(s.test.function, s.test.line, s.jumped) for s in result.reach.sides} == {
        ("loop", 3, False),
        ("loop", 3, True),
        ("loop", 4, False),
        ("loop", 4, True),
    }
    assert len(heard.sides) == 4
    assert set(heard.sides) == result.reach.sides


def test_two_tests_at_one_place_are_numbered_from_the_last() -> None:
    both = run_sides("chain", {"a": 1, "b": 2, "c": 3})
    first = run_sides("chain", {"a": 2, "b": 1, "c": 3})

    places = {(s.test.line, s.test.col) for s in both.reach.sides}
    assert len(places) == 1
    assert {(number, count) for number, count, _ in sides_at(both, 10)} == {(0, 2), (1, 2)}
    assert {(number, count) for number, count, _ in sides_at(first, 10)} == {(1, 2)}


def test_each_compilation_of_a_finally_body_is_a_test_of_its_own() -> None:
    went_on = run_sides("cleanup", {"x": 1, "fail": False})
    raised = run_sides("cleanup", {"x": 1, "fail": True})

    assert raised.failure is not None
    on, out = sides_at(went_on, 20), sides_at(raised, 20)
    assert {count for _, count, _ in on | out} == {2}
    assert {number for number, _, _ in on} != {number for number, _, _ in out}


def test_the_side_taken_before_a_raise_is_kept() -> None:
    result = run_sides("crash", {"x": 1})

    assert result.failure is not None
    assert sides_at(result, 26) == {(0, 1, False)}
