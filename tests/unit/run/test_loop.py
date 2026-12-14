"""The run's loop, a pass at a time: what each pass checks first, and what runs between two."""

import functools
import time
from pathlib import Path

import pytest

from pyct.binding.bind import Seed
from pyct.binding.built import Built
from pyct.branches.plan import Plan
from pyct.branches.tree import Tree
from pyct.core.foundation.branch import Site
from pyct.execution.execute import ExecutionContext, execute
from pyct.results.coverage import Progress, Scope
from pyct.results.record import Stop, StopKind
from pyct.run.bounds import Bounds
from pyct.run.loop import Asker, Solved, Ways, _attempt, solver_answer
from pyct.run.run import run
from pyct.run.target import load_target
from pyct.run.tell import Ask
from pyct.solver.answer import Sat

ONE_CHECK = "targets.flip.one_check::classify"
# `x` built as `n + 1` from a number `n`, for the one check `x < 10`
BUILT = Built("n", {"x": ["+", "n", 1]}, Site("one_check.py", 2, 7))


def no_input_yet() -> Progress:
    """A run's progress before any input, which no stop reads as full; a fresh one per call."""
    return Progress(Scope(file="", lines=frozenset()), frozenset())


def test_a_deadline_that_has_passed_leaves_the_solver_unasked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = load_target("targets.flip.one_check::classify")
    seed = {"x": 3}
    tree = Tree()
    tree.add(run(target, seed).records[0].forks)
    # no cvc5 on the PATH: asking would raise rather than answer
    monkeypatch.setenv("PATH", str(tmp_path))
    call = functools.partial(execute, ExecutionContext(fn=target.fn, file=target.file))

    attempt = _attempt(
        Ways(call), {0: Seed.of(seed)}, tree, Bounds(until=time.monotonic() - 1), no_input_yet()
    )

    assert attempt.record is None
    assert attempt.stop == Stop(kind=StopKind.BUDGET)


def flipped() -> Plan:
    """The plan that flips the one check, ``x`` bound by its term as ``BUILT`` builds it."""
    target = load_target(ONE_CHECK)
    ctx = ExecutionContext(fn=target.fn, file=target.file)
    tree = Tree()
    tree.add(execute(ctx, {"x": 3}, None, BUILT.terms).branches)
    wanted = tree.next()
    assert wanted is not None
    return wanted


def test_an_ask_from_a_number_built_input_holds_its_links() -> None:
    origin = Seed.of({"x": 3}).numbered(BUILT, 2)

    solved = solver_answer(flipped(), origin, 10.0)

    assert isinstance(solved.answer, Sat)
    x, n = solved.answer.model["x"], solved.answer.model["n"]
    assert isinstance(n, int)
    assert x == n + 1 >= 10


class _Numbered(Asker):
    """An asker that answers from ``origin``, a number-built input, not the pass's own."""

    def __init__(self, origin: Seed) -> None:
        self.origin = origin

    def solved(self, wanted: Plan, origin: Seed, limit: float) -> Solved:
        ask = Ask(0, wanted.aim, wanted.path, ())
        return Solved(Sat({"n": 20, "x": 21}), 0.0, ask, origin=self.origin)


def test_a_pass_applies_its_answer_on_the_input_its_ask_named() -> None:
    target = load_target(ONE_CHECK)
    plain = Seed.of({"x": 3})
    numbered = plain.numbered(BUILT, 2)
    tree = Tree()
    tree.add(run(target, {"x": 3}).records[0].forks)
    call = functools.partial(execute, ExecutionContext(fn=target.fn, file=target.file))

    attempt = _attempt(Ways(call, _Numbered(numbered)), {0: plain}, tree, Bounds(), no_input_yet())

    assert attempt.ran is not None
    assert attempt.ran.seed.built == BUILT
    assert attempt.ran.seed.values == {"x": 21, "n": 20}
    assert [fork.expression for fork in attempt.ran.record.forks] == [["<", ["+", "n", 1], 10]]
