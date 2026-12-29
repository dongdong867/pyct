"""A condition whose tries end on a fixed answer, one that holds for one input only: the rewrites
tool says it, counts it, and never takes it for a condition whose tries all failed."""

from collections.abc import Sequence

import pytest

from pyct.results.llm_asks import AskCost, KeptAnswers, Unanswered, Why
from pyct.rewrite.notes import RewriteFailed, RewriteFixed
from pyct.rewrite.tries import Asking, Tried
from pyct.run.notes import AskSkipped
from pyct.run.stuck import Handled, Outcome
from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    one_thread,  # noqa: F401
)
from tests.unit.run.held_moments import HeldMoments, held_moments

# a reply that holds no expression, so its try fails with nothing run
FAILS = "this is not code"
ONE = 's == "1e-30"'
NO_ANSWER = Unanswered(Why.TIMED_OUT, "timed out", AskCost(1))


@pytest.fixture
def held() -> HeldMoments:
    """The tool, its tries' ends given by each test."""
    return held_moments(FakeRewrites([FAILS]))


def test_a_fixed_answer_is_said_and_counted_and_its_condition_is_not_marked_impossible(
    held: HeldMoments, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a condition whose tries end on a fixed answer, whatever the ask after it came to
    monkeypatch.setattr(Asking, "tries", lambda self, around: Tried(True, True, fixed=True))

    # When the tool takes it
    handled = held.take(held.entry(True))

    # Then its side is taken, by a fixed input
    assert handled == Handled((Outcome.TOOK,), asked=True)
    assert held.tool.impossible == set()
    assert held.notes == [RewriteFixed(held.site)]
    assert held.tool.kept_answers == KeptAnswers(symbolic=0, fixed=1)


def test_each_moment_s_kept_answers_are_counted_and_a_symbolic_one_is_not_said_to_be_fixed(
    held: HeldMoments, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given tries that end on a symbolic answer, on a fixed one, and with none kept
    ends = [Tried(True, True), Tried(True, True, fixed=True), Tried(False, True)] * 2
    monkeypatch.setattr(Asking, "tries", lambda self, around: ends.pop(0))
    true, false = held.entry(True), held.entry(False)

    # When the tool takes conditions at moments of their own
    before = held.tool.kept_answers
    for entry in (true, false, false) * 2:
        held.take(entry)

    # Then a condition counts at each moment its tries kept an answer
    assert before == KeptAnswers(symbolic=0, fixed=0)
    assert held.tool.kept_answers == KeptAnswers(symbolic=2, fixed=2)
    assert held.notes == [RewriteFixed(held.site)] * 2


@pytest.mark.parametrize("why", [Why.LIMIT, Why.TIMED_OUT])
def test_a_fixed_answer_whose_next_ask_got_no_answer_took_the_side(
    held: HeldMoments, monkeypatch: pytest.MonkeyPatch, why: Why
) -> None:
    unanswered = Unanswered(why, "no answer", AskCost(2))
    ended = Tried(True, True, unanswered=unanswered, fixed=True)
    monkeypatch.setattr(Asking, "tries", lambda self, around: ended)

    handled = held.take(held.entry(True))

    assert handled == Handled((Outcome.TOOK,), asked=True)
    assert held.tool.kept_answers == KeptAnswers(symbolic=0, fixed=1)
    # the ask is said, or the limit is reached, as when no answer stands, then how the tries ended
    limit = why is Why.LIMIT
    assert held.tool.can_ask is not limit
    said = [] if limit else [AskSkipped("summaries", "no answer")]
    assert held.notes == [*said, RewriteFixed(held.site)]


@pytest.mark.parametrize(
    "replies",
    [
        (ONE, FAILS),
        (ONE, NO_ANSWER),
        (ONE, "impossible"),
        (FAILS, FAILS, ONE, FAILS),
        (FAILS, FAILS, FAILS, ONE),
    ],
    ids=["failed", "unanswered", "impossible", "failed on the last try", "fixed on the last try"],
)
def test_a_condition_that_ended_on_a_fixed_answer_is_not_one_whose_tries_all_failed(
    replies: Sequence[str | Unanswered],
) -> None:
    # Given tries that end on a fixed answer, whatever came before it or after it
    held = held_moments(FakeRewrites([*replies, *replies]))
    entry = held.entry(True)

    # When the tool takes the same condition at two moments
    outcomes = [held.take(entry) for _ in range(2)]

    # Then the same first request is asked again, as after no tries that all failed
    assert outcomes == [Handled((Outcome.TOOK,), asked=True)] * 2
    assert held.tool.all_failed == {}
    assert held.tool.impossible == set()
    requests = held.provider.requests
    assert [len(request.tries) for request in requests] == [*range(len(replies))] * 2
    assert requests[len(replies)] == requests[0]
    # and each moment counts as kept
    assert held.tool.kept_answers == KeptAnswers(symbolic=0, fixed=2)
    assert held.notes.count(RewriteFixed(held.site)) == 2


def test_the_ask_after_a_fixed_answer_lists_the_failed_tries_before_it() -> None:
    held = held_moments(FakeRewrites([FAILS, FAILS, ONE, "impossible"]))

    handled = held.take(held.entry(True))

    assert handled == Handled((Outcome.TOOK,), asked=True)
    tries = held.provider.requests[3].tries
    assert [(each.rewrite, each.fixed) for each in tries] == [
        (FAILS, False),
        (FAILS, False),
        (ONE, True),
    ]
    assert held.tool.kept_answers == KeptAnswers(symbolic=0, fixed=1)


def test_a_question_skipped_as_the_same_counts_no_kept_answer() -> None:
    # Given a condition whose tries all failed
    held = held_moments(FakeRewrites([FAILS]))
    entry = held.entry(True)
    held.take(entry)

    # When the tool takes it at a later moment
    skipped = held.take(entry)

    # Then it is skipped, with nothing counted and nothing said past its 4 failed tries
    assert skipped == Handled((Outcome.SKIPPED,), asked=False)
    assert held.tool.kept_answers == KeptAnswers(symbolic=0, fixed=0)
    assert [type(note) for note in held.notes] == [RewriteFailed] * 4
