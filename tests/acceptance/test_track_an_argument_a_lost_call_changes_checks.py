"""Acceptance tests for the track-an-argument-a-lost-call-changes story's checks through
``run()``: pyct checks a version's changed list on the recorded calls as it checks its answer, and
refuses one whose list differs from the real call's, naming the argument and both lists.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

from pyct.results.llm_asks import SummaryState
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import HEAPPUSH, HEAPPUSH_REVERSED
from tests.acceptance.test_track_an_argument_a_lost_call_changes import PUSHED

REFUSED = "llm: version of _heapq.heappush refused: "
PUSH_ARGS = {"items": [3], "n": 5}
THREE = [{"items": [3], "n": 5}, {"items": [1, 8], "n": 6}, {"items": [], "n": 4}]


def refused(done: Summarized) -> list[str]:
    """The reason each ``refused`` line about `heappush` gives."""
    return [line.removeprefix(REFUSED) for line in done.llm_said() if line.startswith(REFUSED)]


# llm-version-checked, refused on a differing changed list
def test_a_version_whose_changed_list_differs_is_refused() -> None:
    # Given a version of `heappush` that answers None as the real call does but puts the item first
    provider = FakeSummaries([HEAPPUSH_REVERSED])

    # When pyct checks it on the call `pushed` recorded
    done = run_summaries(PUSHED, PUSH_ARGS, provider)

    # Then it is refused for the list it changed, and listed as failed
    [reason] = refused(done)
    assert reason.startswith("heappush([3], 5) changed argument 1 ")
    [listed] = done.result.summaries
    assert listed.state is SummaryState.FAILED


# llm-version-checked, the refusal line
def test_the_refusal_names_the_argument_and_both_changed_lists() -> None:
    # Given a version of `heappush` that puts the item first
    provider = FakeSummaries([HEAPPUSH_REVERSED])

    # When pyct checks it on the call `pushed` recorded
    done = run_summaries(PUSHED, PUSH_ARGS, provider)

    # Then stderr names the call, argument 1, the list the call made and the version's
    reason = "heappush([3], 5) changed argument 1 to [3, 5], the version changed it to [5, 3]"
    assert refused(done) == [reason]


# llm-version-checked, a passed version
def test_a_version_that_changes_the_list_as_the_call_did_passes() -> None:
    # Given a version of `heappush` written as the real function is
    provider = FakeSummaries([HEAPPUSH])

    # When pyct checks it on the three calls `pushed` recorded
    done = run_summaries(PUSHED, THREE, provider)

    # Then it passes on the three, though its last call forks on no tracked value and answers None
    assert refused(done) == []
    [listed] = done.result.summaries
    assert listed.state is not SummaryState.FAILED
    assert listed.checked_on == 3
