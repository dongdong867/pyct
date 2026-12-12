"""A version in use's runner, which calls its compiled code only in an input's own process, and the
versions in use as text, as a fresh interpreter gets them with its request.

pyct's process compiles a version and never runs it, not even its ``def``
statement, as decision
llm-model-written-code-runs-only-in-a-process-of-the-call-s-own says. The
runner holds the compiled code; on its first call, which comes inside an
input's own process at a loss site, it runs the code's module as a
model-run child does (`pyct.run.model_runs`), with the target's builtins
bound, then calls the version by position on the values it is handed, each
call held to the seconds its text names by the time check pyct writes into
the version (`pyct.run.version_form`). Called in the process it is told is
pyct's own, it raises `VersionInPyctProcessError` instead.

A forked input inherits core's table of versions in use
(`pyct.core.entry.calls_in_use`) with each runner in it. A code object does
not pickle, so a fresh interpreter is handed each runner's `VersionText`
instead, read from the table as its request is made, since versions come
into use and are dropped during a run. It compiles each text through the
compile and form check pyct's process uses
(`pyct.run.version_form.compiled_version`), builds the runner itself, which
then has no process to refuse, and fills the table before its input runs. A
text it does not compile leaves its function out of the table: that input
gets the real answers, as it would with no version, and is still a true
input. pyct's process compiled the same text first, so this does not happen
while both run the same pyct.
"""

from __future__ import annotations

import math
import os
import time
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pyct.core.entry import losses
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse, VersionTimeLimitError
from pyct.intercept.model_code import Refused
from pyct.intercept.wrap import bound_builtins
from pyct.run.version_form import PAST, RUNS, TICK, compiled_version


class VersionInPyctProcessError(RuntimeError):
    """A version's runner was called in pyct's own process, which never runs model code."""


@dataclass(frozen=True)
class VersionText:
    """A version in use as a fresh interpreter compiles it: its text as the reply wrote it, its
    function's module and qualified name, the file name its code objects carry, and the seconds
    each call of it may take (`pyct.run.version_checks.VERSION_SECONDS`)."""

    text: str
    name: str
    file: str
    seconds: float


class _Clock:
    """The time check bound to ``TICK``: it raises `VersionTimeLimitError` once the call of the
    version it last started has run its ``seconds``."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.until = math.inf

    def start(self) -> None:
        self.until = time.monotonic() + self.seconds

    def __call__(self) -> None:
        if time.monotonic() > self.until:
            raise VersionTimeLimitError(f"a call ran past {self.seconds} s")


class VersionRunner:
    """A version's call as a loss site makes it: the values going in by position in, the
    version's answer out. The code's module runs on the first call, in the input's process.

    ``home`` is the id of the process the code never runs in: pyct's own, which builds the runner
    a forked input inherits; None in a fresh interpreter, which builds the runner it calls."""

    def __init__(self, code: types.CodeType, text: VersionText, home: int | None) -> None:
        self.code = code
        self.text = text
        self.home = home
        self.clock = _Clock(text.seconds)
        self.version: Callable[..., Any] | None = None

    def __call__(self, *values: object) -> object:
        if self.version is None:
            self.version = self._defined()
        self.clock.start()
        return self.version(*values)

    def _defined(self) -> Callable[..., Any]:
        """The version called by position, its module run in a namespace of its own."""
        if os.getpid() == self.home:
            raise VersionInPyctProcessError("pyct's own process never runs a version")
        namespace: dict[str, object] = {
            "__builtins__": bound_builtins(),
            "math": math,
            TICK: self.clock,
            # the past-run driver hands what it is given, the version called by position
            RUNS: _handed,
        }
        exec(self.code, namespace)
        past = namespace[PAST]
        assert callable(past)
        version = past()
        assert callable(version)
        return version


def _handed(call: Callable[..., Any]) -> Callable[..., Any]:
    return call


def handed_versions() -> tuple[VersionText, ...]:
    """The text of each version in core's table of versions in use now, for a fresh
    interpreter."""
    every = VERSIONS_IN_USE.values()
    return tuple(each.version.text for each in every if isinstance(each.version, VersionRunner))


def install(versions: Iterable[VersionText]) -> None:
    """In a fresh interpreter, before its input runs: put each version it was handed in core's
    table of versions in use, compiled here, its runner built here; each text that does not
    compile is left out."""
    for each in versions:
        code = compiled_version(each.text, each.file)
        if isinstance(code, Refused):
            continue
        losses.load_calls_in_use()
        VERSIONS_IN_USE[each.name] = VersionInUse(VersionRunner(code, each, home=None))
