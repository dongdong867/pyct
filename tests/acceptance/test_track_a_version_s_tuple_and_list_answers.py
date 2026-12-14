"""Acceptance tests for the track-a-version-s-tuple-and-list-answers story's asks through ``run()``:
a function whose recorded answer is a tuple or list of ints, floats, strs or bools gets an ask for
a version, its recorded calls written with the answer as a list.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

from tests.acceptance.llm_summaries import (
    FakeSummaries,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import BIN, FIRST_FIELD, FRACTIONAL, places
from tests.acceptance.test_track_a_lost_call_through_a_version import asked_of


# llm-version-asked, a tuple
def test_a_function_whose_answer_is_a_tuple_of_floats_gets_an_ask() -> None:
    # Given `fractional`, whose `math.modf(x)` loses the tracked `x` and answers a tuple of floats
    provider = FakeSummaries([BIN])

    # When pyct runs it from one seed
    run_summaries(FRACTIONAL, {"x": 3.25}, provider)

    # Then pyct asks for a version of `math.modf`, with the call's answer written as a list
    assert "math.modf" in places(provider)
    assert "modf(3.25) -> [0.25, 3.0]" in asked_of(provider, "math.modf")


# llm-version-asked, a list
def test_a_function_whose_answer_is_a_list_of_strs_gets_an_ask() -> None:
    # Given `first_field`, whose `re.split(",", s)` loses the tracked `s` and answers a list of strs
    provider = FakeSummaries([BIN])

    # When pyct runs it from one seed
    run_summaries(FIRST_FIELD, {"s": "a,b"}, provider)

    # Then pyct asks for a version of `re.split`, with the call and its answer
    assert "re.split" in places(provider)
    assert "split(',', 'a,b') -> ['a', 'b']" in asked_of(provider, "re.split")
