"""Acceptance tests for the keep-a-version-across-runs story's drops, through ``run()``: a version
that a later input drops, by a call it gets wrong or by running past its time limit, leaves the
kept versions, so the next run asks the model about its function.

Each run has summaries on with a fake provider, its package intercepted and each input forked,
and the kept versions in a cache folder of the test's own; no test calls a model.
"""

from pathlib import Path

from pyct.results.llm_asks import SummaryState
from pyct.run.kept_versions import KeptVersions
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    code_reply,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import BOUNDED, POW, POW_NAME, places
from tests.acceptance.test_keep_a_version_across_runs import kept_entries, states_of
from tests.acceptance.test_keep_a_version_across_runs_use import keep
from tests.acceptance.test_track_a_lost_call_through_a_version_drops import drops
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import LONGER

# versions of int's `__pow__` right on `bounded`'s seed, `pow(2, 2, 10)`: one wrong once `n * n`
# reaches 10, and one that loops with no end once it passes 9
SQUARE_CODE = "def __pow__(self, other, mod=None):\n    return self * self"
LOOPS_CODE = (
    "def __pow__(self, other, mod=None):\n"
    "    if self * self > 9:\n"
    "        while True:\n"
    "            pass\n"
    "    return self * self % mod"
)


def run_bounded(provider: FakeSummaries) -> Summarized:
    """`bounded` run from its seed, past the drop."""
    return run_summaries(BOUNDED, {"n": 2}, provider, LONGER)


# llm-version-cache-dropped, the `dropped at input N` line
def test_a_kept_version_a_later_call_gets_wrong_says_dropped() -> None:
    # Given a version of int's `__pow__` kept by an earlier run, wrong once `n * n` reaches 10
    keep(POW_NAME, f"{SQUARE_CODE}\n")
    provider = FakeSummaries([POW], versions=KeptVersions())

    # When pyct runs `bounded`
    done = run_bounded(provider)

    # Then the input that reaches such an `n` says the version is dropped, and no ask was sent
    [(number, reason)] = drops(done)
    n = done.records[number - 1].args["n"]
    assert isinstance(n, int)
    assert reason == f"int.__pow__({n}, 2, 10) was {n * n % 10}, the version gave {n * n}"
    assert provider.requests == []


# llm-version-cache-dropped, its entry is deleted, a wrong call
def test_a_kept_version_a_later_call_gets_wrong_is_deleted(tmp_path: Path) -> None:
    # Given a version of int's `__pow__` kept by an earlier run, wrong once `n * n` reaches 10
    keep(POW_NAME, f"{SQUARE_CODE}\n")
    provider = FakeSummaries([POW], versions=KeptVersions())

    # When pyct runs `bounded`, and an input drops it
    done = run_bounded(provider)

    # Then no version is kept
    assert len(drops(done)) == 1
    assert kept_entries(tmp_path) == []


# llm-version-cache-dropped, its entry is deleted, the 0.5 s limit
def test_a_kept_version_past_its_time_limit_is_deleted(tmp_path: Path) -> None:
    # Given a version of int's `__pow__` kept by an earlier run, which loops once `n * n` passes 9
    keep(POW_NAME, f"{LOOPS_CODE}\n")
    provider = FakeSummaries([POW], versions=KeptVersions())

    # When pyct runs `bounded`, and an input drops it for running past its time limit
    done = run_bounded(provider)

    # Then no version is kept
    [(_, reason)] = drops(done)
    assert reason == "ran past its time limit"
    assert kept_entries(tmp_path) == []


# llm-version-cache-dropped, the next run asks the model
def test_the_run_after_a_drop_asks_the_model() -> None:
    # Given a version of int's `__pow__` kept by an earlier run, which a first run drops
    keep(POW_NAME, f"{SQUARE_CODE}\n")
    run_bounded(FakeSummaries([POW], versions=KeptVersions()))

    # When pyct runs `bounded` again
    provider = FakeSummaries([POW], versions=KeptVersions())
    done = run_bounded(provider)

    # Then the model is asked about int's `__pow__`, and its version is in use
    assert places(provider) == [POW_NAME]
    assert states_of(done) == [SummaryState.IN_USE]


# llm-version-cached, a dropped version is not kept
def test_a_version_the_model_gave_and_an_input_dropped_is_not_kept(tmp_path: Path) -> None:
    # Given a model whose version of int's `__pow__` passes its checks, so it is kept, and is
    # wrong once `n * n` reaches 10
    provider = FakeSummaries([code_reply(SQUARE_CODE)], versions=KeptVersions())

    # When pyct runs `bounded`, and an input drops it
    done = run_bounded(provider)

    # Then the version is not kept
    assert len(drops(done)) == 1
    assert kept_entries(tmp_path) == []
