"""The versions kept across runs: each called function's key, and the folder of kept versions under
``<cache>/llm/versions/``, read, written whole and deleted only while it holds the version given."""

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from pyct.core.foundation.branch import Callee, Changed, GoingIn, LossKind, LossRun, Site
from pyct.results.record import InputRecord
from pyct.results.source_files import SourceFiles
from pyct.run.call_summaries import AskedFunction, asked_function
from pyct.run.code_context import CODE_LIMIT
from pyct.run.kept_versions import KeptVersions, VersionKey, version_key

BIN = "def b(n):\n    return '0b' + format(n, 'b')\n"
OTHER = "def b(n):\n    return 'x'\n"
RELEASE = f"{sys.version_info.major}.{sys.version_info.minor}"
KEY = VersionKey("builtins.bin", python=RELEASE)
OCT = VersionKey("builtins.oct", python=RELEASE)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "cache"
    monkeypatch.setenv("PYCT_CACHE_DIR", str(folder))
    return folder


def binned(line: int) -> InputRecord:
    """An input that called ``bin(3)`` at ``line`` of a target."""
    run = LossRun(
        Site("t.py", line, 4),
        "bin",
        LossKind.CALL,
        (GoingIn("arg1", "3", tracked=True),),
        (Changed("answer", '"0b11"'),),
        Callee("builtins", "bin"),
    )
    return InputRecord(args={"n": 3}, forks=(), covered_lines=frozenset(), losses=(run,))


def python_function(file: Path, source: str) -> AskedFunction:
    """The Python function ``m.f`` whose code starts on the first line of ``file``, holding
    ``source``."""
    file.write_text(source)
    return AskedFunction("m.f", (), Callee("m", "f", str(file), 1))


def entries(cache: Path) -> list[Path]:
    return sorted((cache / "llm" / "versions").iterdir())


def test_the_key_names_the_function_by_module_and_qualified_name() -> None:
    # Given a call of `bin` at one site, and calls of it at two sites
    one = asked_function("builtins.bin", [binned(5)])
    two = asked_function("builtins.bin", [binned(5), binned(9)])

    # When each gets its key
    keys = [version_key(each, SourceFiles()) for each in (one, two)]

    # Then both name `builtins.bin`, and are the same key
    assert keys[0].name == "builtins.bin"
    assert keys[0] == keys[1]


def test_a_python_function_s_key_changes_with_its_source(tmp_path: Path) -> None:
    # Given a Python function's key, then its key once its source changed
    file = tmp_path / "m.py"
    before = version_key(python_function(file, "def f(n):\n    return n\n"), SourceFiles())
    after = version_key(python_function(file, "def f(n):\n    return n + 1\n"), SourceFiles())

    # Then each holds a hash of its source and no Python release, and they differ
    assert before.name == after.name == "m.f"
    assert before.source is not None and before.python is None
    assert before != after


def test_a_function_with_no_source_keys_on_the_python_release() -> None:
    # Given `bin`, which has no Python source
    function = asked_function("builtins.bin", [binned(5)])

    # When it gets its key
    key = version_key(function, SourceFiles())

    # Then the key holds the Python release, X.Y, and no source hash
    assert key == VersionKey("builtins.bin", python=RELEASE)


def test_a_source_past_the_request_s_limit_still_keys_on_its_hash(tmp_path: Path) -> None:
    # Given a Python function whose source is longer than a request may hold
    filler = "\n".join(f"    x{index} = {index}" for index in range(CODE_LIMIT // 10))
    long = f"def f(n):\n{filler}\n    return n\n"
    assert len(long) > CODE_LIMIT
    function = python_function(tmp_path / "m.py", long)

    # When it gets its key
    key = version_key(function, SourceFiles())

    # Then the key still holds its source's hash
    assert key.source is not None and key.python is None


def test_a_function_whose_file_does_not_read_keys_on_the_python_release(tmp_path: Path) -> None:
    # Given a Python function whose file is gone
    function = AskedFunction("m.f", (), Callee("m", "f", str(tmp_path / "gone.py"), 1))

    # When it gets its key
    key = version_key(function, SourceFiles())

    # Then it keys on the Python release, as a function with no source does
    assert key == VersionKey("m.f", python=RELEASE)


def test_a_kept_version_reads_back_under_its_key(cache: Path) -> None:
    # Given a version kept under one key
    key, other = KEY, OCT
    KeptVersions().keep(key, BIN)

    # When a later run reads it
    kept = KeptVersions()

    # Then its key gives the version back, another key none, and the entry is this user's alone
    assert kept.read(key) == BIN
    assert kept.read(other) is None
    (entry,) = entries(cache)
    assert entry.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "spoiled",
    [
        pytest.param(lambda held, _: b"{not json", id="bad JSON"),
        pytest.param(lambda _, other: other, id="another key"),
        pytest.param(
            lambda held, _: json.dumps({**json.loads(held), "version": 5}).encode(),
            id="a version that is not text",
        ),
    ],
)
def test_an_entry_that_does_not_read_as_a_version_is_passed_over(
    cache: Path, spoiled: Callable[[bytes, bytes], bytes]
) -> None:
    # Given two kept versions, then the first one's entry spoiled
    key, other = KEY, OCT
    kept = KeptVersions()
    kept.keep(key, BIN)
    (entry,) = entries(cache)
    kept.keep(other, OTHER)
    (other_entry,) = set(entries(cache)) - {entry}
    entry.write_bytes(spoiled(entry.read_bytes(), other_entry.read_bytes()))

    # When its key is read, then no version is read and nothing is raised
    assert KeptVersions().read(key) is None


def test_an_entry_others_may_write_is_passed_over(cache: Path) -> None:
    # Given a kept version whose entry others may write
    key = KEY
    KeptVersions().keep(key, BIN)
    (entry,) = entries(cache)
    entry.chmod(0o622)

    # When its key is read, then no version is read
    assert KeptVersions().read(key) is None


def test_a_folder_that_cannot_be_read_reads_as_no_version(cache: Path) -> None:
    # Given a kept version, then its cache folder made unreadable
    key = KEY
    KeptVersions().keep(key, BIN)
    cache.chmod(0)

    # When its key is read, then no version is read and nothing is raised
    try:
        assert KeptVersions().read(key) is None
    finally:
        cache.chmod(0o700)


def test_a_folder_that_cannot_be_written_keeps_nothing_and_raises_nothing(cache: Path) -> None:
    # Given a folder of kept versions no one may write in
    key = KEY
    kept = KeptVersions()
    kept.keep(OCT, OTHER)
    folder = cache / "llm" / "versions"
    folder.chmod(0o500)

    # When a version is kept, then nothing is raised and nothing is kept
    try:
        kept.keep(key, BIN)
        assert kept.read(key) is None
    finally:
        folder.chmod(0o700)


def test_a_write_that_fails_leaves_the_old_entry_whole(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a kept version
    key = KEY
    kept = KeptVersions()
    kept.keep(key, BIN)
    before = entries(cache)

    # When a newer version's write fails as it moves into place
    def fail(source: str, target: str) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", fail)
        kept.keep(key, OTHER)

    # Then the old version reads back whole, and no temporary file is left
    assert KeptVersions().read(key) == BIN
    assert entries(cache) == before


def test_forget_leaves_an_entry_that_holds_another_version(cache: Path) -> None:
    # Given a version this run kept, which another run then replaced with a newer one
    key = KEY
    KeptVersions().keep(key, BIN)
    KeptVersions().keep(key, OTHER)

    # When this run forgets the version it kept, then the newer one stays
    kept = KeptVersions()
    kept.forget(key, BIN)
    assert kept.read(key) == OTHER

    # And when it forgets the newer one, then the entry is gone
    kept.forget(key, OTHER)
    assert kept.read(key) is None
    assert entries(cache) == []
