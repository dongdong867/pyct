"""Acceptance tests for the keep-a-version-across-runs story through ``pyct run``: only a run with
``--llm rewrites`` or ``--llm all`` and a model it can use keeps versions under the cache folder,
and a replay neither reads nor writes them; a second run uses the version a first one kept, from
the cache, with no ask.

Each run goes against a stub on localhost, or a closed port, so no test calls a model.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from tests.acceptance.harness import summary_line
from tests.acceptance.llm_stub import (
    Stub,
    closed_port,
    llm_lines,
    llm_run,
    recordings,
    serving,
    sources,
)
from tests.acceptance.lost_calls import BIN, BIN_CODE, BINNED, at

SEED = '{"n": 0}'
REWRITES = ("--llm", "rewrites")


def kept(cache: Path) -> dict[str, bytes]:
    """The entries of the cache folder's kept versions, each by its file name; none when there
    is no folder."""
    folder = cache / "llm" / "versions"
    return {each.name: each.read_bytes() for each in folder.iterdir()} if folder.is_dir() else {}


def keeping(stub: Stub, cache: Path) -> dict[str, bytes]:
    """The entries a run of `binned` with ``--llm rewrites`` against the stub keeps in ``cache``;
    one, for `bin`."""
    stub.reply = BIN
    result = llm_run(stub.port, cache, SEED, *REWRITES, target=BINNED)
    assert result.returncode == 0, result.stderr
    entries = kept(cache)
    assert len(entries) == 1, entries
    return entries


# llm-version-cached, only the version tool
@pytest.mark.parametrize("tool", ["summaries", "seeds"])
def test_a_run_without_llm_rewrites_leaves_the_kept_versions_alone(
    tool: str, stub: Stub, tmp_path: Path
) -> None:
    # Given a version kept for `bin` by a run with `--llm rewrites`
    before = keeping(stub, tmp_path)
    asked = len(stub.received)

    # When pyct runs the same target with another tool alone
    result = llm_run(stub.port, tmp_path, SEED, "--llm", tool, target=BINNED)

    # Then the kept versions are as they were, and no version of `bin` was asked
    assert result.returncode == 0, result.stderr
    assert kept(tmp_path) == before
    assert not any(line.startswith("llm: version of") for line in llm_lines(result.stderr))
    assert not any("Write a Python version of" in str(each.body) for each in stub.received[asked:])


# llm-version-cached, a model it can use
def test_a_run_with_no_key_leaves_the_kept_versions_alone(stub: Stub, tmp_path: Path) -> None:
    # Given a version kept for `bin` by a run with `--llm rewrites`
    before = keeping(stub, tmp_path)
    asked = len(stub.received)

    # When pyct runs the same target with `--llm rewrites` and no key
    result = llm_run(stub.port, tmp_path, SEED, *REWRITES, key=None, target=BINNED)

    # Then it runs without the LLM, and the kept versions are as they were
    assert result.returncode == 0, result.stderr
    assert "running without the LLM" in "\n".join(llm_lines(result.stderr))
    assert kept(tmp_path) == before
    assert len(stub.received) == asked


@dataclass
class Recorded:
    """A run of `binned` with ``--llm rewrites`` that kept a version, with the cache folder it
    kept it in and the recording of its replies."""

    cache: Path
    entries: dict[str, bytes]
    recording: Path


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> Recorded:
    cache = tmp_path_factory.mktemp("recorded")
    with serving(Stub(reply=BIN)) as stub:
        result = llm_run(stub.port, cache, SEED, *REWRITES, target=BINNED)
    assert result.returncode == 0, result.stderr
    [recording] = recordings(cache)
    return Recorded(cache, kept(cache), recording)


def replayed(recorded: Recorded, cache: Path) -> None:
    """A replay of the recording in ``cache``, with no key, against a closed port; its summary
    line says the one ask was answered from the recording, and stderr says no version came
    from the cache."""
    replay = (*REWRITES, "--llm-replay", str(recorded.recording))
    result = llm_run(closed_port(), cache, SEED, *replay, key=None, target=BINNED)
    assert result.returncode == 0, result.stderr
    llm = summary_line(result.stdout)["llm"]
    assert isinstance(llm, dict)
    assert (llm["asks"], llm["replayed"]) == (0, 1)
    assert not any("from the cache" in line for line in llm_lines(result.stderr))


# llm-version-cached, a replay reads none
def test_a_replay_reads_no_kept_version(recorded: Recorded, tmp_path: Path) -> None:
    # Given a version kept for `bin` in a cache folder, and a recording of the run that asked
    assert len(recorded.entries) == 1
    cache = tmp_path / "cache"
    shutil.copytree(recorded.cache, cache)

    # When pyct replays the recording against that folder
    replayed(recorded, cache)

    # Then the version is asked from the recording as the recorded run asked it, and the kept
    # entry is as it was
    assert kept(cache) == recorded.entries


# llm-version-cached, a replay writes none
def test_a_replay_writes_no_kept_version(recorded: Recorded, tmp_path: Path) -> None:
    # Given a recording of a run that kept a version for `bin`
    assert len(recorded.entries) == 1

    # When pyct replays it in a cache folder that holds none
    replayed(recorded, tmp_path)

    # Then no version is kept there
    assert kept(tmp_path) == {}


@dataclass
class Twice:
    """Two runs of `binned` with ``--llm rewrites`` against the stub in one cache folder: the
    first asks and keeps a version of `bin`, the second finds it while the stub replies with no
    version; with the asks the stub had received after each."""

    first: CompletedProcess[str]
    second: CompletedProcess[str]
    asks: tuple[int, int]


@pytest.fixture(scope="module")
def twice(tmp_path_factory: pytest.TempPathFactory) -> Twice:
    cache = tmp_path_factory.mktemp("twice")
    with serving(Stub(reply=BIN)) as stub:
        first = llm_run(stub.port, cache, SEED, *REWRITES, target=BINNED)
        asked = len(stub.received)
        # so that a version in use in the second run can come only from the cache
        stub.reply = "I cannot write one."
        second = llm_run(stub.port, cache, SEED, *REWRITES, target=BINNED)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    return Twice(first, second, (asked, len(stub.received)))


def llm_of(result: CompletedProcess[str]) -> dict[str, object]:
    """The summary line's ``llm`` entry."""
    llm = summary_line(result.stdout)["llm"]
    assert isinstance(llm, dict)
    return llm


def entry_of(result: CompletedProcess[str]) -> dict[str, object]:
    """The summary line's one ``llm.rewrites`` entry."""
    rewrites = llm_of(result)["rewrites"]
    assert isinstance(rewrites, list)
    [entry] = rewrites
    return entry


# llm-version-from-cache, the `from the cache` line
def test_the_second_run_says_from_the_cache_and_sends_no_ask(twice: Twice) -> None:
    # Given a version of `bin` a first run kept
    # When a second run of `binned` comes to `bin`'s turn
    # Then stderr says the version came from the cache, and the stub received no ask
    said = llm_lines(twice.second.stderr)
    assert "llm: version of builtins.bin: from the cache, checked on 1 past runs" in said
    assert twice.asks == (1, 1)


# llm-version-from-cache, comes into use as a reply's version does
def test_the_second_run_s_inputs_again_say_rewrite(twice: Twice) -> None:
    # Given a version of `bin` a first run kept
    # When a second run of `binned` uses it
    # Then an input line of each run says `"source": "rewrite"`
    assert "rewrite" in sources(twice.first.stdout)
    assert "rewrite" in sources(twice.second.stdout)


# llm-version-from-cache, the summary entry says `"from": "cache"`
def test_the_summary_entry_of_a_kept_version_says_from_cache(twice: Twice) -> None:
    # Given a version of `bin` a first run kept
    # When a second run of `binned` uses it
    # Then its summary entry says it came from the cache, in use, with the runs it was checked
    # on and the version
    assert entry_of(twice.second) == {
        "function": "builtins.bin",
        "sites": [at(22, 8)],
        "state": "in use",
        "from": "cache",
        "checked_on": 1,
        "version": f"{BIN_CODE}\n",
    }


# llm-version-from-cache, an asked function's entry says `"from": "model"`
def test_the_summary_entry_of_an_asked_function_says_from_model(twice: Twice) -> None:
    # Given no version kept
    # When a first run of `binned` asks the model about `bin`
    # Then its summary entry says the version came from the model
    assert entry_of(twice.first)["from"] == "model"


# llm-version-from-cache, `llm.asks` leaves out a kept version
def test_llm_asks_leaves_out_a_kept_version(twice: Twice) -> None:
    # Given a first run that asked once about `bin`
    # When a second run uses the version it kept
    # Then the second run's `llm.asks` counts none
    assert (llm_of(twice.first)["asks"], llm_of(twice.second)["asks"]) == (1, 0)


# llm-version-from-cache, adds no tokens
def test_a_kept_version_adds_no_tokens(twice: Twice) -> None:
    # Given a first run whose ask about `bin` spent tokens
    # When a second run uses the version it kept
    # Then the second run spends none
    assert llm_of(twice.first)["tokens"] != {"in": 0, "out": 0}
    assert llm_of(twice.second)["tokens"] == {"in": 0, "out": 0}
