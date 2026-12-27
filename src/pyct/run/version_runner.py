"""A version in use's runner, which calls its compiled code only in an input's own process, and the
versions in use as text, as a fresh interpreter gets them with its request.

pyct's process compiles a version and never runs it, as decision
llm-model-written-code-runs-only-in-a-process-of-the-call-s-own says: a runner
called there raises `VersionInPyctProcessError`. A forked input inherits core's
table of versions in use with each runner in it. A code object does not
pickle, so a fresh interpreter is handed each runner's `VersionText`, compiles
it again (`pyct.run.version_form.compiled_version`) and fills the table before
its input runs; a text it does not compile leaves its function out.
"""

from __future__ import annotations

import math
import os
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pyct.core.entry import losses
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse
from pyct.intercept.model_code import Refused
from pyct.intercept.wrap import bound_builtins
from pyct.run.version_form import CALL, TICK, VersionClock, compiled_version


class VersionInPyctProcessError(RuntimeError):
    """A version's runner was called in pyct's own process, which never runs model code."""


@dataclass(frozen=True)
class VersionText:
    """A version in use as a fresh interpreter compiles it: its text as the reply wrote it, its
    function's module and qualified name, and the file name its code objects carry."""

    text: str
    name: str
    file: str


class VersionRunner:
    """A version's call as a loss site makes it: the values going in, by position and by name, in,
    the version's answer out. The code's module runs on the first call, in the input's process.

    ``home`` is the id of the process the code never runs in: pyct's own, which builds the runner
    a forked input inherits; None in a fresh interpreter, which builds the runner it calls."""

    def __init__(self, code: types.CodeType, text: VersionText, home: int | None) -> None:
        self.code = code
        self.text = text
        self.home = home
        self.clock = VersionClock()
        self.version: Callable[..., Any] | None = None

    def __call__(self, /, *values: object, **named: object) -> object:
        if self.version is None:
            self.version = self._defined()
        self.clock.start()
        return self.version(*values, **named)

    def _defined(self) -> Callable[..., Any]:
        """The version as pyct calls it: the ``CALL`` function that pyct wrote after it, from its
        module run in a namespace of its own."""
        if os.getpid() == self.home:
            raise VersionInPyctProcessError("pyct's own process never runs a version")
        namespace: dict[str, object] = {
            "__builtins__": bound_builtins(),
            "math": math,
            TICK: self.clock,
        }
        exec(self.code, namespace)
        version = namespace[CALL]
        assert callable(version)
        return version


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
