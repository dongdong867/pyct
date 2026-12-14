"""Acceptance tests for the keep-a-version-across-runs story through ``pyct run``: only a run with
``--llm rewrites`` or ``--llm all`` and a model it can use keeps versions under the cache folder,
and a replay neither reads nor writes them.

Each run goes against a stub on localhost, or a closed port, so no test calls a model.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.acceptance.harness import summary_line
from tests.acceptance.llm_stub import Stub, closed_port, llm_lines, llm_run, recordings, serving
from tests.acceptance.lost_calls import BIN, BINNED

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
