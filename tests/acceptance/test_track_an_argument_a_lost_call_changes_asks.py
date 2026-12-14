"""Acceptance tests for the track-an-argument-a-lost-call-changes story through ``run()``: a call
pyct does not follow that changes a tracked list or dict it was given gets an ask for a version,
whatever its answer, and the request shows the changed list beside the answer and asks for a
version that changes it in place.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

from tests.acceptance.llm_summaries import (
    FakeSummaries,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import HEAPPUSH, places
from tests.acceptance.test_track_a_lost_call_through_a_version import asked_of
from tests.acceptance.test_track_an_argument_a_lost_call_changes import PUSHED

PUSH_ARGS = {"items": [3], "n": 5}
HEAPPUSH_NAME = "_heapq.heappush"


# llm-version-asked, whatever the answer
def test_a_call_that_changes_a_list_gets_an_ask_whatever_its_answer() -> None:
    # Given `pushed`, whose `heapq.heappush(items, n)` changes the tracked `items` and answers None
    provider = FakeSummaries([HEAPPUSH])

    # When pyct runs it from one seed
    run_summaries(PUSHED, PUSH_ARGS, provider)

    # Then pyct asks for a version of `_heapq.heappush`
    assert HEAPPUSH_NAME in places(provider)


# llm-version-asked, the changed list beside the answer
def test_the_request_shows_the_changed_list_beside_the_answer() -> None:
    # Given `pushed`, whose `heapq.heappush(items, n)` turns `[3]` into `[3, 5]`
    provider = FakeSummaries([HEAPPUSH])

    # When pyct runs it from one seed
    run_summaries(PUSHED, PUSH_ARGS, provider)

    # Then the request writes the recorded call with its answer and the list after it
    shown = "heappush([3], 5) -> None, changed argument 1 to [3, 5]"
    assert shown in asked_of(provider, HEAPPUSH_NAME)


# llm-version-asked, a version that changes the list in place
def test_the_request_asks_for_a_version_that_changes_it_in_place() -> None:
    # Given `pushed`, whose `heapq.heappush(items, n)` changes the tracked `items`
    provider = FakeSummaries([HEAPPUSH])

    # When pyct runs it from one seed
    run_summaries(PUSHED, PUSH_ARGS, provider)

    # Then the request asks for a version that changes the lists and dicts it is given in place,
    # and says its body may call a method such as `xs.append(v)` as a statement
    text = asked_of(provider, HEAPPUSH_NAME)
    assert "changes the lists and dicts it is given in place, as the real one does" in text
    assert "xs.append(v)" in text
