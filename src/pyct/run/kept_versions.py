"""The versions kept across runs, one entry per called function under ``<cache>/llm/versions/``.

A version is kept under its function's key (``VersionKey``): the function's module and qualified
name, such as ``builtins.bin``, so every call site of one function, and every run that shares the
cache folder, finds the same entry. A Python function whose file reads also keys on a hash of its
source, so a changed function is asked about again; any other function keys on the Python release
``X.Y`` instead, since a builtin can behave differently on another release.

An entry is a JSON object, ``{"key", "version"}``, in a file named by a hash of its key. It holds
code a later run compiles and runs, so it is kept as the substituted code is
(``pyct.intercept.cache``): in folders that are this user's alone, read only while the file is this
user's alone, and written whole beside its place and then moved in, so two runs writing one key
leave one whole entry. An entry that does not read as JSON, or holds another key or a version that
is not text, reads as no version. A folder that cannot be made, read or written keeps nothing, said
once as a warning.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass

from pyct.intercept.cache import (
    CACHE_VARIABLE,
    NotOwnedError,
    cache_folder,
    owned_bytes,
    owned_folder,
    write_whole,
)
from pyct.results.source_files import SourceFiles
from pyct.run.call_summaries import AskedFunction, function_source

logger = logging.getLogger(__name__)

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
    """The called function's key, from its source as the run's ``files`` read it."""
    source = function_source(function, files)
    if source is None:
        release = f"{sys.version_info.major}.{sys.version_info.minor}"
        return VersionKey(function.name, python=release)
    return VersionKey(function.name, source=hashlib.sha256(source.encode()).hexdigest())


class KeptVersions:
    """The versions kept under ``<cache>/llm/versions/``, in the cache folder named when first
    used."""

    def __init__(self) -> None:
        self._warned = False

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
        if self._warned:
            return
        self._warned = True
        logger.warning(
            "pyct cannot keep the LLM's versions in %s (%s), so a later run asks the model again; "
            "%s names another folder",
            cache_folder().joinpath(*_FOLDERS),
            why,
            CACHE_VARIABLE,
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
