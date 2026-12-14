"""Acceptance tests for the keep-a-version-across-runs story's write, through ``run()``: a version
that passed both checks and ends the run in use or checked is kept in the cache folder under its
function's key; one that did not pass is not; and a cache folder that cannot be used, or an entry
that does not read as a version, leaves the run asking as it did.

Each run has summaries on with a fake provider, its package intercepted and each input forked,
and the kept versions in a cache folder of the test's own; no test calls a model.
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from pyct.results.llm_asks import AskCost, SummaryState, Unanswered, Why
from pyct.run import isolation, model_runs
from pyct.run.kept_versions import KeptVersions, VersionKey
from pyct.run.summaries import SummaryReply, SummaryRequest
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import (
    BIN,
    BIN_CODE,
    BINNED,
    BOTH,
    POW,
    POW_CODE,
    POW_NAME,
    POW_WRONG,
    SHIFTED,
)
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import LONGER

RELEASE = f"{sys.version_info.major}.{sys.version_info.minor}"
BIN_KEY = {"name": "builtins.bin", "source": None, "python": RELEASE}
POW_KEY = {"name": POW_NAME, "source": None, "python": RELEASE}


def kept_entries(cache: Path) -> list[dict[str, object]]:
    """Each entry kept under the cache folder, read as JSON, in the order of their names."""
    folder = cache / "llm" / "versions"
    return [json.loads(each.read_text()) for each in sorted(folder.iterdir())]


def states_of(done: Summarized) -> list[SummaryState]:
    return [each.state for each in done.result.summaries]


# llm-version-cached, a version in use
def test_a_version_in_use_is_kept_for_its_function(tmp_path: Path) -> None:
    # Given `shifted`, whose `pow(n, 1, 4)` loses the tracked `n`, and a version of int's
    # `__pow__` that passes its checks
    provider = FakeSummaries([POW], versions=KeptVersions())

    # When pyct runs it
    done = run_summaries(SHIFTED, {"n": 3}, provider, LONGER)

    # Then the version is in use, and one entry holds it under the function's module and
    # qualified name and the Python release
    assert states_of(done) == [SummaryState.IN_USE]
    assert kept_entries(tmp_path) == [{"key": POW_KEY, "version": f"{POW_CODE}\n"}]


def checked(monkeypatch: pytest.MonkeyPatch) -> Summarized:
    # a process that runs a second thread once pyct asked, so each later input runs in pyct's own
    # process and the version stays checked
    provider = FakeSummaries([BIN], versions=KeptVersions())
    monkeypatch.setattr(isolation, "running", lambda: 2 if provider.requests else 1)
    monkeypatch.setattr(isolation, "_named", lambda target: False)
    return run_summaries(BINNED, {"n": 2}, provider, LONGER)


# llm-version-cached, a checked version
def test_a_checked_version_not_used_in_pyct_s_process_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given `binned` and a version of `bin` that passes its checks, in a process that moves its
    # inputs to pyct's own once pyct asked
    # When pyct runs it
    done = checked(monkeypatch)

    # Then the version ends the run checked, not used in pyct's own process, and it is kept
    assert states_of(done) == [SummaryState.CHECKED]
    assert "llm: version of builtins.bin not used: inputs run in pyct's own process" in done.said
    assert kept_entries(tmp_path) == [{"key": BIN_KEY, "version": f"{BIN_CODE}\n"}]


@dataclass
class Unchecked(FakeSummaries):
    """A provider that, given a ``monkeypatch``, has its second ask come in a process that runs a
    second thread, so no child can check the version."""

    monkeypatch: pytest.MonkeyPatch | None = None

    def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered:
        if len(self.requests) == 1 and self.monkeypatch is not None:
            self.monkeypatch.setattr(model_runs, "running", lambda: 2)
        return super().summarize(request)


NO_ANSWER = Unanswered(Why.TIMED_OUT, "timed out after 30 s", AskCost(1))


# llm-version-cached, a version that did not pass
@pytest.mark.parametrize(
    ("second", "state"),
    [
        (POW_WRONG, SummaryState.FAILED),
        ("I cannot write one.", SummaryState.FAILED),
        (NO_ANSWER, SummaryState.UNANSWERED),
        (POW, SummaryState.UNCHECKED),
    ],
    ids=["refused", "no code block", "unanswered", "unchecked"],
)
def test_a_version_that_did_not_pass_is_not_kept(
    second: str | Unanswered,
    state: SummaryState,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `both`, which loses `n` at `bin` and then at int's `__pow__`, a version of `bin` that
    # passes its checks, and for `__pow__` a version a check refuses, a reply with no code block,
    # no answer, or a version whose check cannot run
    provider = Unchecked([BIN, second], versions=KeptVersions())
    if state is SummaryState.UNCHECKED:
        provider.monkeypatch = monkeypatch

    # When pyct runs it
    done = run_summaries(BOTH, {"n": 3}, provider, LONGER)

    # Then `__pow__` ends in the state and only `bin`'s version is kept
    assert [(each.function, each.state) for each in done.result.summaries] == [
        ("builtins.bin", SummaryState.IN_USE),
        (POW_NAME, state),
    ]
    assert [each["key"] for each in kept_entries(tmp_path)] == [BIN_KEY]


# llm-version-cached, a cache folder that cannot be used
def test_a_run_whose_cache_folder_cannot_be_used_asks_as_today(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Given a cache folder whose `llm` is a file, so no folder of kept versions can be made
    (tmp_path / "llm").write_text("not a folder")
    provider = FakeSummaries([POW], versions=KeptVersions())

    # When pyct runs `shifted`
    with caplog.at_level(logging.WARNING):
        done = run_summaries(SHIFTED, {"n": 3}, provider, LONGER)

    # Then it asks once and its version comes into use as with no kept versions, and one
    # warning says nothing can be kept
    assert [request.place for request in provider.requests] == [POW_NAME]
    assert states_of(done) == [SummaryState.IN_USE]
    warned = [each for each in caplog.records if "cannot keep the LLM's versions" in each.message]
    assert len(warned) == 1
    assert (tmp_path / "llm").read_text() == "not a folder"


# llm-version-cached, an entry that does not read as a version
def test_a_run_passes_over_an_entry_that_is_not_a_version_and_asks(tmp_path: Path) -> None:
    # Given the entry for `bin`'s key, edited into text that is no JSON
    KeptVersions().keep(VersionKey("builtins.bin", python=RELEASE), "def bin(x):\n    return ''\n")
    (entry,) = (tmp_path / "llm" / "versions").iterdir()
    entry.write_text("{not json")
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned`
    done = run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then it asks as it does with no entry, and the version that passed takes the entry's place
    assert [request.place for request in provider.requests] == ["builtins.bin"]
    assert states_of(done) == [SummaryState.IN_USE]
    assert kept_entries(tmp_path) == [{"key": BIN_KEY, "version": f"{BIN_CODE}\n"}]
