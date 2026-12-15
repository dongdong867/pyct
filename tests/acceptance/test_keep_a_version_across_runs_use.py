"""Acceptance tests for the keep-a-version-across-runs story's use, through ``run()``: where a run
would ask about a function, it first checks the version kept for it on this run's recorded calls;
one that passes comes into use with no ask, said ``from the cache``, and one that fails is
refused, said ``from the cache``, deleted, and asked about.

Each run has summaries on with a fake provider, its package intercepted and each input forked,
and the kept versions in a cache folder of the test's own; no test calls a model.
"""

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from pyct.cli.llm import note_line
from pyct.results.llm_asks import SummaryState
from pyct.results.record import Source
from pyct.run import version_checks
from pyct.run.isolation import Isolation
from pyct.run.kept_versions import KeptVersions, VersionKey
from pyct.run.model_runs import ModelCall
from pyct.run.notes import VersionRead
from pyct.run.process import InputStartError
from tests.acceptance.llm_summaries import (
    TOKENS,
    FakeSummaries,
    Summarized,
    code_reply,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import (
    BIN,
    BIN_CODE,
    BINNED,
    BOTH,
    POW_CODE,
    POW_NAME,
    places,
)
from tests.acceptance.test_keep_a_version_across_runs import (
    BIN_KEY,
    RELEASE,
    kept_entries,
    states_of,
)
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import LONGER

BIN_TEXT = f"{BIN_CODE}\n"
# a version of `bin` that gives `bin(5)`'s answer on every call, and one a check refuses on
# `bin(5)`
FIVE_TEXT = 'def bin(x):\n    return "0b101"\n'
WRONG_TEXT = "def bin(x):\n    return str(x)\n"
# a reply that holds no code block
NO_CODE = "I cannot write one."


def keep(name: str, version: str) -> None:
    """Keep ``version`` for the called function ``name``, as an earlier run with no source for it
    would."""
    KeptVersions().keep(VersionKey(name, python=RELEASE), version)


def origins_of(done: Summarized) -> list[tuple[str, SummaryState, str]]:
    """Each function the summary line lists, with its state and where its version came from."""
    return [(each.function, each.state, each.origin) for each in done.result.summaries]


# llm-version-from-cache, checked first on this run's recorded calls
def test_a_kept_version_is_checked_on_this_run_s_recorded_calls() -> None:
    # Given a version of `bin` kept by an earlier run
    keep("builtins.bin", BIN_TEXT)
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned` from three seeds, each of which records a call of `bin`
    done = run_summaries(BINNED, [{"n": 5}, {"n": 6}, {"n": 9}], provider, LONGER)

    # Then the kept version is checked on those three calls
    [summary] = done.result.summaries
    assert (summary.origin, summary.checked_on) == ("cache", 3)


# llm-version-from-cache, the `from the cache` line
def test_a_kept_version_that_passes_says_from_the_cache() -> None:
    # Given a version of `bin` kept by an earlier run
    keep("builtins.bin", BIN_TEXT)
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned`
    done = run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then stderr gives the version's code, as for a reply's, then says it came from the cache
    # and the calls it was checked on
    said = [line for line in done.llm_said() if line.startswith("llm: version of builtins.bin")]
    assert said == [
        note_line(VersionRead("builtins.bin", BIN_TEXT)),
        "llm: version of builtins.bin: from the cache, checked on 1 past runs",
    ]


# llm-version-from-cache, comes into use as a reply's version does
def test_a_kept_version_comes_into_use_and_its_inputs_say_rewrite() -> None:
    # Given a version of `bin` kept by an earlier run, and a model whose reply holds no version
    keep("builtins.bin", BIN_TEXT)
    provider = FakeSummaries([NO_CODE], versions=KeptVersions())

    # When pyct runs `binned`
    done = run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then the kept version is in use and an input it gave says `rewrite`
    assert states_of(done) == [SummaryState.IN_USE]
    assert any(record.source is Source.REWRITE for record in done.records)


# llm-version-from-cache, sends no ask
def test_a_kept_version_sends_no_ask() -> None:
    # Given a version of `bin` kept by an earlier run
    keep("builtins.bin", BIN_TEXT)
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned`
    run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then no ask is sent
    assert provider.requests == []


# llm-version-from-cache, the token limit reached before a turn
def test_a_kept_version_is_used_after_the_token_limit_stopped_the_asks() -> None:
    # Given `both`, which loses `n` at `bin` and then at int's `__pow__`, a version of `__pow__`
    # kept by an earlier run, and a token limit the ask about `bin` reaches
    keep(POW_NAME, f"{POW_CODE}\n")
    provider = FakeSummaries([BIN], limit=sum(TOKENS), versions=KeptVersions())

    # When pyct runs it
    done = run_summaries(BOTH, {"n": 3}, provider, LONGER)

    # Then only `bin` is asked about, and the kept version of `__pow__` is in use
    assert places(provider) == ["builtins.bin"]
    assert origins_of(done) == [
        ("builtins.bin", SummaryState.IN_USE, "model"),
        (POW_NAME, SummaryState.IN_USE, "cache"),
    ]


# llm-version-from-cache, a refused kept version says `from the cache`
def test_a_kept_version_this_run_refuses_says_from_the_cache() -> None:
    # Given a version of `bin` kept by an earlier run that gives `bin(5)`'s answer on every call
    keep("builtins.bin", FIVE_TEXT)
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned` from `{"n": 3}`
    done = run_summaries(BINNED, {"n": 3}, provider, LONGER)

    # Then stderr says the kept version is refused, from the cache, on this run's call
    assert (
        "llm: version of builtins.bin refused: from the cache, bin(3) was '0b11', the version"
        " gave '0b101'"
    ) in done.said


# llm-version-from-cache, its entry is deleted
def test_a_kept_version_this_run_refuses_is_deleted(tmp_path: Path) -> None:
    # Given a version of `bin` kept by an earlier run that a check refuses, and a model whose
    # reply holds no version
    keep("builtins.bin", WRONG_TEXT)
    provider = FakeSummaries([NO_CODE], versions=KeptVersions())

    # When pyct runs `binned`
    run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then no version is kept
    assert kept_entries(tmp_path) == []


# llm-version-from-cache, the run then asks the model; a C function of an upgraded library
def test_a_kept_version_this_run_refuses_leads_to_an_ask() -> None:
    # Given a version of `bin` kept by an earlier run that this run's call contradicts
    keep("builtins.bin", WRONG_TEXT)
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned`
    done = run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then the model is asked about `bin`, and its version is in use
    assert places(provider) == ["builtins.bin"]
    assert origins_of(done) == [("builtins.bin", SummaryState.IN_USE, "model")]


# An entry edited outside the form
def test_a_kept_entry_outside_the_form_is_refused_and_deleted(tmp_path: Path) -> None:
    # Given an entry for `bin` edited into code outside a version's form, and a model whose
    # reply holds no version
    keep("builtins.bin", "import os\ndef bin(x):\n    return os.name\n")
    provider = FakeSummaries([NO_CODE], versions=KeptVersions())

    # When pyct runs `binned`
    done = run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then it is refused, said from the cache, and deleted
    refused = "llm: version of builtins.bin refused: from the cache, "
    assert any(line.startswith(refused) for line in done.said)
    assert kept_entries(tmp_path) == []


# A refused kept version replaced by a reply that passes
def test_a_reply_that_passes_replaces_a_refused_kept_version(tmp_path: Path) -> None:
    # Given a version of `bin` kept by an earlier run that this run's call contradicts, and a
    # model whose version passes
    keep("builtins.bin", WRONG_TEXT)
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned`
    run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then the model's version is kept in the refused one's place
    assert kept_entries(tmp_path) == [{"key": BIN_KEY, "version": BIN_TEXT}]


def no_child(call: ModelCall, until: float) -> object:
    raise InputStartError("no process left")


# A kept version whose check cannot run
def test_a_kept_version_whose_check_could_not_run_stays_kept_with_no_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a version of `bin` kept by an earlier run, and no child that can start to check it
    keep("builtins.bin", BIN_TEXT)
    monkeypatch.setattr(version_checks, "run_model", no_child)
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs `binned`
    done = run_summaries(BINNED, {"n": 5}, provider, LONGER)

    # Then no ask is sent, the version is unchecked, and it stays kept
    assert provider.requests == []
    assert origins_of(done) == [("builtins.bin", SummaryState.UNCHECKED, "cache")]
    assert kept_entries(tmp_path) == [{"key": BIN_KEY, "version": BIN_TEXT}]


class Reads(KeptVersions):
    """Kept versions that keep the key of each read."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: list[VersionKey] = []

    def read(self, key: VersionKey) -> str | None:
        self.keys.append(key)
        return super().read(key)


# Inputs in pyct's own process
def test_inputs_in_pyct_s_own_process_read_no_kept_version() -> None:
    # Given a version of `bin` kept by an earlier run, which a run whose inputs run in processes
    # of their own reads
    keep("builtins.bin", BIN_TEXT)
    apart = Reads()
    run_summaries(BINNED, {"n": 5}, FakeSummaries([BIN], versions=apart), LONGER)
    assert [key.name for key in apart.keys] == ["builtins.bin"]
    versions = Reads()

    # When pyct runs `binned` with its inputs in pyct's own process
    done = run_summaries(
        BINNED, {"n": 5}, FakeSummaries([BIN], versions=versions), LONGER, Isolation.IN_PROCESS
    )

    # Then no kept version is read
    assert versions.keys == []
    assert "llm: version of builtins.bin not used: inputs run in pyct's own process" in done.said


HELPER = "def label(n):\n    return bin(n)[2:]\n"
EDITED = "def label(n):\n    t = bin(n)\n    return t[2:]\n"
TARGET = (
    "from kepthelper import label\n\n\n"
    "def labeled(n: int) -> str:\n"
    "    t = label(n)\n"
    '    if t == "111":\n'
    '        return "seven"\n'
    '    return "other"\n'
)
LABELED = "keptpkg.main::labeled"
LABEL = code_reply(
    "def label(n):\n"
    "    if n == 0:\n"
    '        return "0"\n'
    '    digits = ""\n'
    "    while n > 0:\n"
    "        digits = str(n % 2) + digits\n"
    "        n = n // 2\n"
    "    return digits"
)


@pytest.fixture
def helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A module ``kepthelper``, outside the target's package ``keptpkg``, both in a folder on
    ``sys.path``; the helper's file is given back. Each is dropped from ``sys.modules`` after."""
    code = tmp_path / "code"
    (code / "keptpkg").mkdir(parents=True)
    (code / "keptpkg" / "__init__.py").write_text("")
    (code / "keptpkg" / "main.py").write_text(TARGET)
    (code / "kepthelper.py").write_text(HELPER)
    monkeypatch.syspath_prepend(str(code))
    yield code / "kepthelper.py"
    dropped()


def dropped() -> None:
    """The helper and the target dropped from ``sys.modules``, so a run imports them afresh."""
    for name in [name for name in sys.modules if name.split(".")[0] in ("keptpkg", "kepthelper")]:
        del sys.modules[name]
    importlib.invalidate_caches()


# llm-version-cached, a Python function's key holds its source's hash
def test_a_changed_python_function_is_asked_about_again(helper: Path) -> None:
    # Given a version of the helper's `label` kept by a first run, which a second run uses from
    # the cache while its source is the same
    first = FakeSummaries([LABEL], versions=KeptVersions())
    run_summaries(LABELED, {"n": 5}, first, LONGER)
    dropped()
    same = FakeSummaries([LABEL], versions=KeptVersions())
    run_summaries(LABELED, {"n": 5}, same, LONGER)
    assert (places(first), places(same)) == (["kepthelper.label"], [])

    # When its source is edited and pyct runs the target again
    dropped()
    helper.write_text(EDITED)
    edited = FakeSummaries([LABEL], versions=KeptVersions())
    run_summaries(LABELED, {"n": 5}, edited, LONGER)

    # Then the model is asked about it again
    assert places(edited) == ["kepthelper.label"]


# a callable object's callee is its class, which has no file of its own
OBJECT_HELPER = (
    "class Label:\n    def __call__(self, n):\n        return bin(n)[2:]\n\n\nlabel = Label()\n"
)
OBJECT_EDITED = (
    "class Label:\n    def __call__(self, n):\n        t = bin(n)\n        return t[2:]\n\n\n"
    "label = Label()\n"
)
OBJECT_LABEL = LABEL.replace("def label(n)", "def Label(n)")


# llm-version-cached, a Python function's key holds its source's hash
def test_a_changed_callable_object_is_asked_about_again(helper: Path) -> None:
    # Given a version of a callable object kept by a first run, which a second run uses from the
    # cache while its module is the same
    helper.write_text(OBJECT_HELPER)
    first = FakeSummaries([OBJECT_LABEL], versions=KeptVersions())
    run_summaries(LABELED, {"n": 5}, first, LONGER)
    dropped()
    same = FakeSummaries([OBJECT_LABEL], versions=KeptVersions())
    run_summaries(LABELED, {"n": 5}, same, LONGER)
    assert (places(first), places(same)) == (["kepthelper.Label"], [])

    # When the class's source is edited and pyct runs the target again
    dropped()
    helper.write_text(OBJECT_EDITED)
    edited = FakeSummaries([OBJECT_LABEL], versions=KeptVersions())
    run_summaries(LABELED, {"n": 5}, edited, LONGER)

    # Then the model is asked about it again
    assert places(edited) == ["kepthelper.Label"]
