"""A condition and side the model called impossible: the rewrites tool asks about it no more, its
other side is asked about as before, and the solver still tries it."""

import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from pyct.binding.bind import Seed
from pyct.branches.plan import plan
from pyct.core.foundation.branch import Branch, Site
from pyct.results.causes import Condition, Reason, WhyEntry
from pyct.results.coverage import Scope
from pyct.results.llm_asks import AskCost, KeptAnswers, Unanswered, Why
from pyct.results.record import MissWhy, Source
from pyct.rewrite.ask import GivenUp
from pyct.rewrite.notes import RewriteFixed, RewriteImpossible
from pyct.rewrite.tries import Asking, Tried
from pyct.run.notes import AskSkipped, Note
from pyct.run.rewrites import Rewrites
from pyct.run.stuck import Handled, Moment, Outcome
from pyct.run.tell import Tell, Told
from tests.acceptance.llm_rewrites import (
    TOKENS,
    FakeRewrites,
    one_thread,  # noqa: F401
    run_rewrites,
)
from tests.unit.run.test_rewrites import COUNTED, LONG, loaded


@dataclass
class Impossible:
    """The tool for COUNTED, with a plan the solver ran out on kept for each side of line 2, whose
    model answers ``impossible`` to each ask."""

    provider: FakeRewrites
    notes: list[Note]
    tool: Rewrites
    site: Site
    moments: int = 0

    def entry(self, side: bool, reason: Reason = Reason.NOT_TAKEN) -> WhyEntry:
        return WhyEntry(self.site.file, (3,), reason, condition=Condition(self.site, side))

    def take(self, *entries: WhyEntry) -> Handled:
        """What the tool does with ``entries`` at the next moment."""
        self.moments += 1
        going = types.SimpleNamespace(
            stopped=None, bounds=types.SimpleNamespace(until=None), pause=lambda seconds: None
        )
        return self.tool.take(entries, Moment(self.moments, entries, run=going))  # pyrefly: ignore[bad-argument-type]


@pytest.fixture
def impossible() -> Impossible:
    target = loaded(COUNTED)
    notes: list[Note] = []
    provider = FakeRewrites(["impossible"])
    tool = Rewrites(provider, target, Told(Scope.of_module(target.file), Tell(noted=notes.append)))
    site = Site(target.file, 2, 7)
    for side in (True, False):
        wanted = plan((Branch(["==", ["float", "s"], 1e-30], not side, site),))
        condition = Condition(site, side)
        origin = Seed.of({"s": "0", "n": 0})
        tool.given_up[condition] = GivenUp(condition, wanted, origin, MissWhy.TIMEOUT)
    return Impossible(provider, notes, tool, site)


def test_a_condition_called_impossible_is_not_asked_about_again_and_its_other_side_is(
    impossible: Impossible,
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
    impossible: Impossible,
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


def test_a_fixed_answer_is_said_and_counted_and_its_condition_is_not_marked_impossible(
    impossible: Impossible, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a condition whose tries end on a fixed answer, whatever the ask after it came to
    monkeypatch.setattr(Asking, "tries", lambda self, around: Tried(True, True, fixed=True))

    # When the tool takes it
    handled = impossible.take(impossible.entry(True))

    # Then its side is taken, by a fixed input
    assert handled == Handled((Outcome.TOOK,), asked=True)
    assert impossible.tool.impossible == set()
    assert impossible.notes == [RewriteFixed(impossible.site)]
    assert impossible.tool.kept_answers == KeptAnswers(symbolic=0, fixed=1)


def test_each_moment_s_kept_answers_are_counted_and_a_symbolic_one_is_not_said_to_be_fixed(
    impossible: Impossible, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given tries that end on a symbolic answer, on a fixed one, and with none kept
    ends = [Tried(True, True), Tried(True, True, fixed=True), Tried(False, True)] * 2
    monkeypatch.setattr(Asking, "tries", lambda self, around: ends.pop(0))
    true, false = impossible.entry(True), impossible.entry(False)

    # When the tool takes conditions at moments of their own
    before = impossible.tool.kept_answers
    for entry in (true, false, false) * 2:
        impossible.take(entry)

    # Then a condition counts at each moment its tries kept an answer
    assert before == KeptAnswers(symbolic=0, fixed=0)
    assert impossible.tool.kept_answers == KeptAnswers(symbolic=2, fixed=2)
    assert impossible.notes == [RewriteFixed(impossible.site)] * 2


@pytest.mark.parametrize("why", [Why.LIMIT, Why.TIMED_OUT])
def test_a_fixed_answer_whose_next_ask_got_no_answer_took_the_side(
    impossible: Impossible, monkeypatch: pytest.MonkeyPatch, why: Why
) -> None:
    unanswered = Unanswered(why, "no answer", AskCost(2))
    ended = Tried(True, True, unanswered=unanswered, fixed=True)
    monkeypatch.setattr(Asking, "tries", lambda self, around: ended)

    handled = impossible.take(impossible.entry(True))

    assert handled == Handled((Outcome.TOOK,), asked=True)
    assert impossible.tool.kept_answers == KeptAnswers(symbolic=0, fixed=1)
    # the ask is said, or the limit is reached, as when no answer stands, then how the tries ended
    limit = why is Why.LIMIT
    assert impossible.tool.can_ask is not limit
    said = [] if limit else [AskSkipped("summaries", "no answer")]
    assert impossible.notes == [*said, RewriteFixed(impossible.site)]
