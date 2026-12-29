"""A condition and side the model called impossible: the rewrites tool asks about it no more, its
other side is asked about as before, and the solver still tries it."""

from pathlib import Path

import pytest

from pyct.results.causes import Reason
from pyct.results.record import Source
from pyct.rewrite.notes import RewriteImpossible
from pyct.run.stuck import Handled, Outcome
from tests.acceptance.llm_rewrites import (
    TOKENS,
    FakeRewrites,
    one_thread,  # noqa: F401
    run_rewrites,
)
from tests.unit.run.held_moments import HeldMoments, held_moments
from tests.unit.run.test_rewrites import LONG


@pytest.fixture
def impossible() -> HeldMoments:
    """The tool, whose model answers ``impossible`` to each ask."""
    return held_moments(FakeRewrites(["impossible"]))


def test_a_condition_called_impossible_is_not_asked_about_again_and_its_other_side_is(
    impossible: HeldMoments,
) -> None:
    true, false = impossible.entry(True), impossible.entry(False)

    first = impossible.take(true)
    # the condition's own no fork entry shares its site and side
    alone = impossible.take(true, impossible.entry(True, Reason.NO_FORK))
    beside = impossible.take(true, false)

    assert first == Handled((Outcome.IMPOSSIBLE,), asked=True)
    assert alone == Handled((Outcome.IMPOSSIBLE,) * 2, asked=False)
    assert beside == Handled((Outcome.IMPOSSIBLE,) * 2, asked=True)
    assert [request.condition.side for request in impossible.provider.requests] == [True, False]
    assert impossible.notes == [RewriteImpossible(impossible.site, side) for side in (True, False)]


def test_a_reply_of_impossible_that_reaches_the_token_limit_records_both(
    impossible: HeldMoments,
) -> None:
    impossible.provider.limit = sum(TOKENS)
    true, false = impossible.entry(True), impossible.entry(False)

    first = impossible.take(true, false)
    second = impossible.take(true, false)

    assert impossible.tool.can_ask is False
    assert first == Handled((Outcome.IMPOSSIBLE, Outcome.SKIPPED), asked=True)
    assert second == Handled((Outcome.IMPOSSIBLE, Outcome.SKIPPED), asked=False)


def test_the_solver_s_own_input_still_takes_a_side_called_impossible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # line 5's true side is unsat until an input takes 9 passes of the loop, since x % 8 is at
    # most 7; the run is stuck before that, after 5 inputs that cover no new line
    code = (
        "def reached(x, n):\n    count = 0\n    while count < n:\n        count += 1\n"
        "    if x % 8 + count == 16:\n        return 1\n    return 0\n"
    )
    (tmp_path / "late_side.py").write_text(code)
    monkeypatch.syspath_prepend(str(tmp_path))
    provider = FakeRewrites(["impossible"])

    ran = run_rewrites("late_side::reached", {"x": 0, "n": 0}, provider, LONG)

    [request] = provider.requests
    assert (request.place, request.answer) == ("late_side:5:7", "unsat")
    [said] = [at for at, line in enumerate(ran.said) if line.startswith("llm: ")]
    [taken] = [at for at, record in enumerate(ran.records, 1) if 6 in record.covered_lines]
    assert ran.said.index(f"input {taken}") > said
    assert ran.records[taken - 1].source is Source.SOLVER
