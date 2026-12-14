"""Acceptance tests for the track-a-version-s-tuple-and-list-answers story through ``run()``: a
function whose recorded answer is a tuple or list of ints, floats, strs or bools gets an ask for a
version, its recorded calls written with the answer as a list, and once the version is in use
later inputs fork on the items of the call's answer through it.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

import math
import re
from typing import cast

from tests.acceptance.llm_summaries import (
    FakeSummaries,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import BIN, FIRST_FIELD, FRACTIONAL, MODF, RE_SPLIT, places
from tests.acceptance.test_track_a_lost_call_through_a_version import asked_of
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import (
    after_checked,
    forks_at,
    holds,
    versioned,
)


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

    # Then pyct asks for a version of `re.split`, with the call's answer
    assert "re.split" in places(provider)
    assert " -> ['a', 'b']" in asked_of(provider, "re.split")


# llm-version-in-use, a tuple's items
def test_later_inputs_fork_on_each_item_of_a_tuple_answer() -> None:
    # Given `fractional`, whose `math.modf(x)` loses the tracked `x`, and a version of `math.modf`
    # When pyct runs it past the version's check
    done = versioned(FRACTIONAL, {"x": 3.25}, MODF)

    # Then each later input forks on the version's term at `fraction == 0.5`, and some input
    # covers `return "half"`, each such input one whose real fraction is 0.5
    for record in after_checked(done):
        [fork] = forks_at(record, 131)
        assert holds(fork.expression, "x"), record
    halves = [record.args["x"] for record in after_checked(done) if 132 in record.covered_lines]
    assert halves, done.said
    assert [math.modf(cast(float, x))[0] for x in halves] == [0.5] * len(halves)


# llm-version-in-use, a list's items
def test_later_inputs_fork_on_each_item_of_a_list_answer() -> None:
    # Given `first_field`, whose `re.split(",", s)` loses the tracked `s`, and a version of
    # `re.split` that answers with the tracked string's own split, a tracked list
    # When pyct runs it past the version's check
    done = versioned(FIRST_FIELD, {"s": "b,c"}, RE_SPLIT)

    # Then each later input forks on the version's term at `fields[0] == "a"`, and some input
    # covers `return "a"`, each such input one whose real first field is "a"
    for record in after_checked(done):
        [fork] = forks_at(record, 138)
        assert holds(fork.expression, "s"), record
    firsts = [record.args["s"] for record in after_checked(done) if 139 in record.covered_lines]
    assert firsts, done.said
    assert [re.split(",", cast(str, s))[0] for s in firsts] == ["a"] * len(firsts)
