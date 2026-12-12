"""Acceptance tests for the track-a-lost-call-through-a-version story's drops through ``run()``: a
called function's version in use is checked on every later call, and the first call where it and
the real call disagree, or where it runs past its time limit or the input's deadline, gives that
input the real value plain and drops the version at every call site for the rest of the run.

Each run has summaries on with a fake provider, its package intercepted and each input forked; no
test calls a model.
"""

import re

from pyct.config.budget import Budget
from pyct.config.goal import Goal
from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.results.failure import FailureKind
from pyct.results.record import InputRecord, Source
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    code_reply,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import BOUNDED, DEEP, at, place, places
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import (
    after_checked,
    downgraded,
    n_of,
    state_of,
    versioned,
)

POW_NAME = "builtins.int.__pow__"
# the site of `pow(n, 2, 10)` in `bounded`, as stderr writes it
POW_SITE = at(84, 8)
# a version of int's `__pow__` that is right on `bounded`'s seed, `pow(2, 2, 10)`, and wrong
# once `n * n` reaches 10
SQUARE = code_reply("def __pow__(self, other, mod=None):\n    return self * self")
# versions right on the seed that, once `n * n` passes 9, loop with no end, or stay in one
# power of plain ints that takes far longer than any run
LOOPS = code_reply(
    "def __pow__(self, other, mod=None):\n"
    "    if self * self > 9:\n"
    "        while True:\n"
    "            pass\n"
    "    return self * self % mod"
)
HANGS = code_reply(
    "def __pow__(self, other, mod=None):\n"
    "    if self * self > 9:\n"
    "        k = 7 ** 10 ** 10\n"
    "    return self * self % mod"
)
DROPPED = re.compile(rf"llm: version of {re.escape(POW_NAME)} dropped at input (\d+): (.*)")


def drops(done: Summarized) -> list[tuple[int, str]]:
    """Each ``dropped at input`` line about int's `__pow__`, as its input's number and reason."""
    found = [DROPPED.fullmatch(line) for line in done.llm_said()]
    return [(int(match[1]), match[2]) for match in found if match is not None]


def dropped_input(done: Summarized) -> InputRecord:
    """The one input that dropped the version."""
    [(number, _)] = drops(done)
    return done.records[number - 1]


# llm-version-dropped, a disagreement and a different answer
def test_the_first_later_call_the_version_gets_wrong_drops_it() -> None:
    # Given `bounded` and a version of int's `__pow__` that is wrong once `n * n` reaches 10
    # When pyct runs it
    done = versioned(BOUNDED, {"n": 2}, SQUARE)

    # Then the first input whose `n * n` reaches 10 drops the version and gets the real value
    # plain, the inputs before it record no downgrade, and the version is listed dropped
    after = after_checked(done)
    first = next(record for record in after if n_of(record) ** 2 >= 10)
    assert dropped_input(done) is first
    assert downgraded(first, "__pow__") == [POW_SITE]
    for record in after[: after.index(first)]:
        assert downgraded(record, "__pow__") == [], record
    assert state_of(done) == "dropped"


# llm-version-dropped, the time limit
def test_a_version_past_its_time_limit_in_an_input_is_dropped() -> None:
    # Given `bounded` and a version of int's `__pow__` that loops with no end once `n * n` passes 9
    # When pyct runs it
    done = versioned(BOUNDED, {"n": 2}, LOOPS)

    # Then the input that reaches the loop gets the real value plain, ends as it would with no
    # version, and drops the version
    record = dropped_input(done)
    assert n_of(record) ** 2 > 9
    assert downgraded(record, "__pow__") == [POW_SITE]
    assert record.failure is None
    assert state_of(done) == "dropped"


# llm-version-dropped, earlier inputs keep their lines
def test_inputs_the_version_gave_before_the_drop_keep_their_lines() -> None:
    # Given `bounded` and a version of int's `__pow__` that is wrong once `n * n` reaches 10
    # When pyct runs it
    done = versioned(BOUNDED, {"n": 2}, SQUARE)

    # Then each input after the check and before the drop keeps its summary label in the run's
    # records and its stdout line
    after = after_checked(done)
    before = after[: after.index(dropped_input(done))]
    assert before
    for record in before:
        number = done.records.index(record)
        assert done.result.records[number].source is Source.SUMMARY
        assert '"source": "summary"' in done.printed[number][0]


# llm-version-dropped, the mismatch line
def test_the_drop_line_names_the_input_the_call_and_both_answers() -> None:
    # Given `bounded` and a version of int's `__pow__` that is wrong once `n * n` reaches 10
    # When pyct runs it
    done = versioned(BOUNDED, {"n": 2}, SQUARE)

    # Then stderr names the input, the call as Python writes it, and both answers
    [(number, reason)] = drops(done)
    n = n_of(done.records[number - 1])
    assert reason == f"int.__pow__({n}, 2, 10) was {n * n % 10}, the version gave {n * n}"


# llm-version-dropped, the time-limit line
def test_the_drop_line_says_the_version_ran_past_its_time_limit() -> None:
    # Given `bounded` and a version of int's `__pow__` that loops with no end once `n * n` passes 9
    # When pyct runs it
    done = versioned(BOUNDED, {"n": 2}, LOOPS)

    # Then stderr says the version ran past its time limit at that input
    [(number, reason)] = drops(done)
    assert n_of(done.records[number - 1]) ** 2 > 9
    assert reason == "ran past its time limit"


# a version of int's `__pow__` right on `deep`'s seed, `n = 3`, that is wrong at the first site,
# `pow(n, 1, 2)`, once `n` passes 9
PAST_NINE = code_reply(
    "def __pow__(self, other, mod=None):\n"
    "    if self > 9:\n"
    "        return self % 4\n"
    "    return self % mod"
)
# the four sites of int's `__pow__` in `deep`
DEEP_SITES = [at(36, 8), at(37, 8), at(38, 8), at(40, 11)]


# llm-version-dropped, every site
def test_a_drop_at_one_site_drops_the_version_at_every_site() -> None:
    # Given `deep`, whose four `pow` calls share int's `__pow__`, and a version of it that is wrong
    # at the first site once `n` passes 9
    provider = FakeSummaries([PAST_NINE])

    # When pyct runs it past full coverage, for failures
    done = run_summaries(DEEP, {"n": 3}, provider, Limits(plateau=Plateau(20), goal=Goal.BUGS))

    # Then the input that drops it records the downgrade at all four sites, and so does each
    # input after it
    record = dropped_input(done)
    assert n_of(record) > 9
    later = done.records[done.records.index(record) :]
    for each in later:
        assert sorted(downgraded(each, "__pow__")) == DEEP_SITES, each


# llm-version-dropped, plain for the rest of the run
def test_after_a_drop_the_function_stays_plain_with_no_ask_again() -> None:
    # Given `bounded` and a version of int's `__pow__` that is wrong once `n * n` reaches 10
    provider = FakeSummaries([SQUARE])

    # When pyct runs it
    done = versioned(BOUNDED, {"n": 2}, SQUARE, provider=provider)

    # Then pyct asked once, and each input from the drop on records the downgrade
    assert places(provider) == [place(84, 8)]
    record = dropped_input(done)
    for each in done.records[done.records.index(record) :]:
        assert downgraded(each, "__pow__") == [POW_SITE], each
    assert state_of(done) == "dropped"


# a version that hangs in one call written in C, where no loop turn checks the time
def test_a_version_still_running_at_the_input_s_deadline_is_dropped() -> None:
    # Given `bounded`, a version of int's `__pow__` that stays in one power of plain ints once
    # `n * n` passes 9, and a run of a few seconds
    provider = FakeSummaries([HANGS])

    # When pyct runs it
    done = run_summaries(BOUNDED, {"n": 2}, provider, Limits(budget=Budget(6)))

    # Then the input that meets the power ends on the run's deadline, and the version was
    # dropped there first, said as past its time limit
    [(number, reason)] = drops(done)
    record = done.records[number - 1]
    assert n_of(record) ** 2 > 9
    assert record.failure is not None
    assert record.failure.kind is FailureKind.TIMEOUT
    assert reason == "ran past its time limit"
