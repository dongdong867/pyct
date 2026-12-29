"""A condition whose tries all failed: the rewrites tool asks about it again only once its first
request has changed."""

from pyct.results.causes import Reason
from pyct.results.llm_asks import AskCost, Unanswered, Why
from pyct.rewrite.notes import RewriteFailed
from pyct.run.stuck import Handled, Outcome
from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    one_thread,  # noqa: F401
)
from tests.unit.run.held_moments import held_moments

# a reply that holds no expression, so its try fails with nothing run
FAILS = "this is not code"


def test_the_same_request_is_skipped_unsaid_as_no_ask_and_the_other_side_is_asked() -> None:
    held = held_moments(FakeRewrites([FAILS]))
    true, false = held.entry(True), held.entry(False)

    first = held.take(true)
    said = list(held.notes)
    alone = held.take(true)

    assert first == Handled((Outcome.GAVE_UP,), asked=True)
    assert alone == Handled((Outcome.SKIPPED,), asked=False)
    assert held.notes == said
    assert [type(note) for note in said] == [RewriteFailed] * 4

    beside = held.take(true, false)

    assert beside == Handled((Outcome.SKIPPED, Outcome.GAVE_UP), asked=True)
    sides = [request.condition.side for request in held.provider.requests]
    assert sides == [True] * 4 + [False] * 4


def test_a_changed_request_is_asked_and_then_is_the_one_compared() -> None:
    held = held_moments(FakeRewrites([FAILS]))
    # the condition recorded no fork at the first moment, and the solver ran out on it later
    no_fork, timed_out = held.entry(True, Reason.NO_FORK), held.entry(True)

    outcomes = [held.take(entry) for entry in (no_fork, timed_out, timed_out)]

    assert outcomes == [
        Handled((Outcome.GAVE_UP,), asked=True),
        Handled((Outcome.GAVE_UP,), asked=True),
        Handled((Outcome.SKIPPED,), asked=False),
    ]
    answers = [request.answer for request in held.provider.requests]
    assert answers == ["no fork"] * 4 + ["timeout"] * 4


def test_tries_an_unanswered_ask_ended_are_asked_again_with_the_same_request() -> None:
    unanswered = Unanswered(Why.TIMED_OUT, "timed out", AskCost(1))
    held = held_moments(FakeRewrites([FAILS, unanswered, FAILS]))
    entry = held.entry(True)

    outcomes = [held.take(entry) for _ in range(3)]

    assert outcomes == [
        Handled((Outcome.SKIPPED,), asked=True),
        Handled((Outcome.GAVE_UP,), asked=True),
        Handled((Outcome.SKIPPED,), asked=False),
    ]
    requests = held.provider.requests
    assert [len(request.tries) for request in requests] == [0, 1, 0, 1, 2, 3]
    assert requests[2] == requests[0]
