"""The versions kept across runs, one entry per called function under ``<cache>/llm/versions/``.

An entry holds code a later run compiles and runs, so it is kept as the substituted code is
(``pyct.intercept.cache``): in folders that are this user's alone, and written whole.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from pyct.intercept.cache import (
    NotOwnedError,
    cache_folder,
    owned_bytes,
    owned_folder,
    warn_once,
    write_whole,
)
from pyct.results.source_files import SourceFiles
from pyct.run.call_summaries import AskedFunction, function_source

# the folders under ``<cache>`` that hold the entries
_FOLDERS = ("llm", "versions")


@dataclass(frozen=True)
class VersionKey:
    """A kept version's key: the called function's module and qualified name, and the hash of its
    source for a Python function whose file reads, else the Python release ``X.Y``."""

    name: str
    source: str | None = None
    python: str | None = None


def version_key(function: AskedFunction, files: SourceFiles) -> VersionKey:
    """The called function's key, from the source its code is read from through the run's ``files``.

    A ``def`` found for the function keys on its source, and on the whole text of its module's file
    too when that is another file than the code's, as for a wrapper ``functools.wraps`` named for
    the function it wraps. Python code with no ``def`` to find, such as a lambda or a callable
    object's class, keys on its files' whole text and the Python release. A function with no
    Python source keys on the release alone.
    """
    own = function_source(function, files)
    texts = [] if own is None else [own]
    texts.extend(_file_texts(function, files, found=own is not None))
    release = f"{sys.version_info.major}.{sys.version_info.minor}"
    if not texts:
        return VersionKey(function.name, python=release)
    digest = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    return VersionKey(function.name, source=digest, python=release if own is None else None)


def _file_texts(function: AskedFunction, files: SourceFiles, *, found: bool) -> list[str]:
    """The whole text of each file that holds more of the function's source than its found
    ``def``: the code's own file when no ``def`` was found, and the file of the callee's module
    when that is another file than the code's and the module is loaded."""
    callee = function.callee
    if callee is None:
        return []
    named = [callee.file] if callee.file is not None and not found else []
    module = getattr(sys.modules.get(callee.module), "__file__", None)
    if isinstance(module, str) and module.endswith(".py") and not _same_file(module, callee.file):
        named.append(module)
    reads = [files.read(each) for each in named]
    return [read[0] for read in reads if read is not None]


def _same_file(first: str, second: str | None) -> bool:
    """Whether ``second`` names the file ``first`` does."""
    return second is not None and os.path.realpath(first) == os.path.realpath(second)


class KeptVersions:
    """The versions kept under ``<cache>/llm/versions/``, in the cache folder named when first
    used."""

    def __init__(self) -> None:
        self._warned: set[Path] = set()

    def read(self, key: VersionKey) -> str | None:
        """The version kept under ``key``, or None when no entry reads as one."""
        entry = self._entry(key)
        held = None if entry is None else owned_bytes(entry)
        return None if held is None else _held_version(held, key)

    def keep(self, key: VersionKey, version: str) -> None:
        """Keep ``version`` under ``key``, in place of any version kept there."""
        entry = self._entry(key)
        if entry is None:
            return
        data = json.dumps({"key": asdict(key), "version": version}).encode()
        try:
            write_whole(cache_folder(), entry, data)
        except OSError as error:
            self._cannot_keep(str(error))

    def forget(self, key: VersionKey, version: str) -> None:
        """Delete the entry under ``key`` while it holds ``version``, so a newer version another
        run kept there stays."""
        entry = self._entry(key)
        if entry is None or self.read(key) != version:
            return
        try:
            os.unlink(entry)
        except OSError as error:
            self._cannot_keep(str(error))

    def _entry(self, key: VersionKey) -> str | None:
        """The path of the entry under ``key``, or None when the folder cannot be used."""
        folder = self._folder
        if folder is None:
            return None
        named = json.dumps(asdict(key), sort_keys=True).encode()
        return os.path.join(folder, f"{hashlib.sha256(named).hexdigest()[:32]}.json")

    @functools.cached_property
    def _folder(self) -> str | None:
        """The folder of entries, made when missing, or None when it cannot be made or is not
        this user's alone."""
        try:
            return str(owned_folder(*_FOLDERS))
        except OSError as error:
            self._cannot_keep(error.strerror or type(error).__name__)
        except NotOwnedError as error:
            self._cannot_keep(str(error))
        return None

    def _cannot_keep(self, why: str) -> None:
        """Say once that versions cannot be kept, with the first reason met."""
        warn_once(
            self._warned,
            cache_folder().joinpath(*_FOLDERS),
            "the LLM's versions",
            why,
            "a later run asks the model again",
        )


def _held_version(held: bytes, key: VersionKey) -> str | None:
    """The version an entry's bytes hold under ``key``, or None when they hold none."""
    try:
        entry = json.loads(held)
    except ValueError:
        return None
    if not isinstance(entry, dict) or entry.get("key") != asdict(key):
        return None
    version = entry.get("version")
    return version if isinstance(version, str) else None
