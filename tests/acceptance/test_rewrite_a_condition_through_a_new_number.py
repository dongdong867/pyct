"""Acceptance tests for the rewrite-a-condition-through-a-new-number story: a reply may name a new
number, a condition on it and how a parameter is built from it; pyct solves the condition on the
number, builds the parameter from the answer in Python and runs the target on the built input.

Each runs ``run()`` with a fake ``RewriteProvider`` that answers fixed text, on
``targets.rewrites.digits::big``, whose line 2 holds ``int(s) > 10**30`` at column 23.
"""

from pyct.results.record import InputRecord, Source
from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    file_of,
    llm_said,
    one_thread,  # noqa: F401
    run_rewrites,
)

BIG = "targets.rewrites.digits::big"
F = file_of("digits")
AT = f"llm: summary for {F}:2:23"
NUMBER = "n: int\nn > 10**30\ns = str(n)"
# the number a parameter of the target's own name cannot be
NAMED_AS_A_PARAMETER = "s: int\ns > 10**30\ns = str(s)"


def rewrite_inputs(records: list[InputRecord]) -> list[InputRecord]:
    return [record for record in records if record.source is Source.SUMMARY]


# llm-rewrite-new-number
def test_a_number_form_reply_gives_an_input_that_takes_the_wanted_side() -> None:
    # Given a reply that names a number, a condition on it and the build of s from it
    # When the run is stuck on line 2 and the rewrite is asked for
    ran = run_rewrites(BIG, {"s": "5"}, FakeRewrites([NUMBER]))

    # Then the input built from the solved number runs line 3, which the condition guards
    [first, *_] = rewrite_inputs(ran.records)
    assert 3 in first.covered_lines
    assert 3 not in ran.result.coverage.uncovered[F]
    assert not any(line.startswith(f"{AT}, try ") for line in llm_said(ran.said))


# llm-rewrite-new-number
def test_the_built_input_is_s_written_from_the_solved_number() -> None:
    # Given the same reply
    # When the solver answers the number's condition
    ran = run_rewrites(BIG, {"s": "5"}, FakeRewrites([NUMBER]))

    # Then the first input's s is the number written as a str, with 31 digits, and has no n
    [first, *_] = rewrite_inputs(ran.records)
    assert first.args == {"s": "1000000000000000000000000000001"}


# llm-rewrite-kept
def test_a_number_form_rewrite_is_checked_on_four_inputs() -> None:
    # Given the same reply, whose condition every number above 10**30 meets
    provider = FakeRewrites([NUMBER])

    # When the run asks for it once
    ran = run_rewrites(BIG, {"s": "5"}, provider)

    # Then its first input and 3 more, each built from another number, run on the real code
    found = rewrite_inputs(ran.records)
    assert len(found) == 4
    assert len({record.args["s"] for record in found}) == 4
    assert all(3 in record.covered_lines for record in found)
    assert llm_said(ran.said)[-1] == f"{AT}: took the wanted side on 4 inputs"
    assert len(provider.requests) == 1


# llm-rewrite-new-number
def test_a_number_that_names_a_parameter_fails_its_try() -> None:
    # Given a reply whose number is named s, a parameter of the target
    # When the run asks for the rewrite
    ran = run_rewrites(BIG, {"s": "5"}, FakeRewrites([NAMED_AS_A_PARAMETER]))

    # Then the try fails with the reason, and no input comes of it
    said = llm_said(ran.said)
    assert f"{AT}, try 1: s names a parameter" in said
    assert rewrite_inputs(ran.records) == []


# llm-rewrite-new-number
def test_the_next_ask_carries_a_refused_number_form() -> None:
    # Given a first reply that names a parameter as its number, then one that does not
    provider = FakeRewrites([NAMED_AS_A_PARAMETER, NUMBER])

    # When the run asks again after the first try failed
    run_rewrites(BIG, {"s": "5"}, provider)

    # Then the second request carries the first reply and its reason
    [earlier] = provider.requests[1].tries
    assert earlier.rewrite == "s > 10**30, with s = str(s)"
    assert earlier.reason == "s names a parameter"
