"""Acceptance tests for the track-a-lost-call-through-a-version story's checks through ``run()``:
pyct checks a version on the recorded calls before it keeps it, refuses one that disagrees with a
real call, raises where it answered, runs past its time limit or is outside the form, and says
which call disagreed; a refused version is never used.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.results.llm_asks import SummaryState
from pyct.results.record import Source
from pyct.run.isolation import Isolation
from pyct.run.run import run
from pyct.run.setup import Setup
from pyct.run.target import interception, load_target
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    code_reply,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import BIN, BIN_WRONG, BINNED, FRACTIONAL, QUARTER, SHIFTED

REFUSED = "llm: version of builtins.bin refused: "
THREE = [{"n": 5}, {"n": 2}, {"n": 3}]
# a version of `math.modf` that calls int and float, which pyct's substitution reaches
MODF_CONVERTED = code_reply("def modf(x):\n    return (x - int(x), float(int(x)))")


def refused(done: Summarized) -> list[str]:
    """The reason each ``refused`` line about `bin` gives."""
    return [line.removeprefix(REFUSED) for line in done.llm_said() if line.startswith(REFUSED)]


def state_of(done: Summarized) -> SummaryState:
    [listed] = done.result.summaries
    return listed.state


# llm-version-checked
def test_a_version_that_disagrees_with_a_recorded_call_is_refused_and_named() -> None:
    # Given a version of `bin` that leaves out the prefix
    provider = FakeSummaries([BIN_WRONG])

    # When pyct checks it on the call `binned` recorded
    done = run_summaries(BINNED, {"n": 5}, provider)

    # Then it is refused, and stderr names the call it disagreed on
    [reason] = refused(done)
    assert reason.startswith("bin(5) ")
    assert state_of(done) is SummaryState.FAILED


# llm-version-checked, passes on each answer
def test_a_version_that_gives_every_recorded_answer_passes() -> None:
    # Given a version of `bin` that gives the answer of every int
    provider = FakeSummaries([BIN])

    # When pyct checks it on the three calls `binned` recorded
    done = run_summaries(BINNED, THREE, provider)

    # Then it passes on the three and comes into use
    assert refused(done) == []
    [listed] = done.result.summaries
    assert (listed.state, listed.checked_on) == (SummaryState.IN_USE, 3)


# llm-version-checked, a version that calls int and float
def test_a_version_that_calls_int_and_float_passes_and_comes_into_use() -> None:
    # Given `fractional`, whose `math.modf(x)` loses the tracked `x`, and a version of it that
    # calls int and float
    provider = FakeSummaries([MODF_CONVERTED])

    # When pyct checks it on the call `fractional` recorded on 3.25
    done = run_summaries(FRACTIONAL, {"x": 3.25}, provider)

    # Then it passes on that call and ends in use
    assert [line for line in done.llm_said() if " refused: " in line] == []
    assert "llm: version of math.modf: checked on 1 past runs" in done.llm_said()
    [listed] = done.result.summaries
    assert (listed.function, listed.state, listed.checked_on) == (
        "math.modf",
        SummaryState.IN_USE,
        1,
    )


# llm-version-checked, the checked line
def test_a_passed_version_says_it_was_checked_on_the_past_runs() -> None:
    # Given a version of `bin` that gives the answer of every int
    provider = FakeSummaries([BIN])

    # When pyct checks it on the three calls `binned` recorded
    done = run_summaries(BINNED, THREE, provider)

    # Then stderr says it was checked on the three, one of them not shown to the model
    checked = "llm: version of builtins.bin: checked on 3 past runs, 1 of them not shown"
    assert checked in done.llm_said()


# llm-version-checked, the refused line
def test_a_refused_version_names_the_call_its_answer_and_the_version_s() -> None:
    # Given a version of `bin` that leaves out the prefix
    provider = FakeSummaries([BIN_WRONG])

    # When pyct checks it on the call `binned` recorded on 5
    done = run_summaries(BINNED, {"n": 5}, provider)

    # Then stderr names the call, the real answer and the version's
    assert refused(done) == ["bin(5) was '0b101', the version gave '5'"]


# llm-version-checked, never used
def test_a_refused_version_is_never_used_and_the_run_goes_on_plain() -> None:
    # Given `shifted` and a reply the check refuses as a version of int's `__pow__`: a formula
    # of `n` alone, which raises on the call's three values
    provider = FakeSummaries([QUARTER])
    limits = Limits(plateau=Plateau(8))

    # When pyct runs it with summaries, and again with none
    done = run_summaries(SHIFTED, {"n": 3}, provider, limits)
    setup = Setup(isolation=Isolation.IN_PROCESS)
    with interception(SHIFTED):
        alone = run(load_target(SHIFTED), {"n": 3}, limits=limits, setup=setup)

    # Then no input came from a version, and the run took the plain run's inputs
    assert all(record.source is not Source.REWRITE for record in done.records)
    assert [record.args for record in done.records] == [record.args for record in alone.records]


# a version that loops forever on a past run
def test_a_version_past_its_time_limit_on_a_past_run_is_refused() -> None:
    # Given a version of `bin` that never returns
    provider = FakeSummaries([code_reply("def bin(x):\n    while True:\n        pass")])

    # When pyct checks it on the call `binned` recorded on 2
    done = run_summaries(BINNED, {"n": 2}, provider)

    # Then it is refused, said as past its time limit on that call
    assert refused(done) == ["ran past its time limit on bin(2)"]


# a version that raises on a recorded call where the real call answered
def test_a_version_that_raises_on_a_recorded_call_is_refused() -> None:
    # Given a version of `bin` that raises
    provider = FakeSummaries([code_reply('def bin(x):\n    raise ValueError("no")')])

    # When pyct checks it on the call `binned` recorded on 2
    done = run_summaries(BINNED, {"n": 2}, provider)

    # Then it is refused, said with the real answer and what the version raised
    assert refused(done) == ["bin(2) was '0b10', the version raised ValueError"]


# a version outside the form
def test_a_version_outside_the_form_is_failed_and_stderr_says_why() -> None:
    # Given a version of `bin` that imports
    provider = FakeSummaries([code_reply('import math\n\n\ndef bin(x):\n    return "0b"')])

    # When pyct reads it
    done = run_summaries(BINNED, {"n": 2}, provider)

    # Then it is refused with the form's reason, and listed as failed
    assert refused(done) == ["a version may not import"]
    assert state_of(done) is SummaryState.FAILED
