"""The recorded calls that answered None or an object (``LossRun.unfit``), which summaries ask
about by each call's name, ``LossRun.call``, such as ``re.match('a+b', _)``: which names wait for
their turn, and why one gets no ask.

A name waits for its turn once a recorded call of it gave None, or gave an object the calling
function tests (``pyct.run.tested_answers``). No ask is made for a lookup in a plain dict, for a
call pyct cannot write down, or for a function that also gave a plain answer in a recorded run.
That last is compared by the function's module and qualified name, and, for a cached function,
whose name every cached function shares, by the call's site and callee.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pyct.core.foundation.branch import Callee, LossRun, Site
from pyct.results.source_files import SourceFiles
from pyct.run.tested_answers import is_tested

# the callee name of every `functools.lru_cache` wrapper
_CACHED = "functools._lru_cache_wrapper"
# the lookup pyct follows itself, which on an empty dict can only give None
_DICT_GET = "builtins.dict.get"
LOOKS_UP = "it looks up a key in a plain dict"
NOT_WRITTEN = "no recorded call pyct can write down"
ALSO_PLAIN = "the function also gave a plain answer"
UNTESTED = "no recorded call gave None, and the calling function does not test the object"

# a function as a plain answer of it is matched: its name, or a cached one's site and callee
type _Function = str | tuple[Site, Callee | None]


def _function_of(run: LossRun) -> _Function:
    name = run.name if run.callee is None else run.callee.name
    return (run.site, run.callee) if name == _CACHED else name


@dataclass
class ObjectCalls:
    """The calls that answered None or an object, heard so far in the run."""

    files: SourceFiles = field(default_factory=SourceFiles)
    # each call name heard, with the functions that gave its runs
    functions: dict[str, set[_Function]] = field(default_factory=dict)
    ready: set[str] = field(default_factory=set)
    # why each name that is not ready waits, as heard so far
    waits: dict[str, str] = field(default_factory=dict)
    plain: set[_Function] = field(default_factory=set)
    # each function with a call pyct could not write down, with its name
    unwritten: dict[_Function, str] = field(default_factory=dict)
    # whether the answer of the call at each site, by its callee's text, is tested, read once
    tested: dict[tuple[Site, str], bool] = field(default_factory=dict)

    def heard_plain(self, run: LossRun) -> None:
        """A run that answered plain data."""
        self.plain.add(_function_of(run))

    def heard(self, run: LossRun) -> bool:
        """A run that answered None or an object: whether its call's name is ready to be asked
        about."""
        function = _function_of(run)
        if run.call is None:
            self.unwritten[function] = run.name if run.callee is None else run.callee.name
            return False
        self.functions.setdefault(run.call, set()).add(function)
        if run.callee is not None and run.callee.name == _DICT_GET:
            self.waits[run.call] = LOOKS_UP
        elif run.unfit == "None" or self._tested(run.site, run.name):
            self.ready.add(run.call)
        else:
            self.waits.setdefault(run.call, UNTESTED)
        return run.call in self.ready

    def _tested(self, site: Site, name: str) -> bool:
        key = (site, name)
        if key not in self.tested:
            self.tested[key] = is_tested(site, name, self.files)
        return self.tested[key]

    def skipped(self, name: str) -> str | None:
        """Why the call ``name``, ready for its turn, gets no ask, or None when it gets one."""
        gave_plain = self.functions.get(name, set()) & self.plain
        return ALSO_PLAIN if gave_plain else None

    def never_ready(self) -> list[tuple[str, str]]:
        """Each call name that never was ready, with why, and each function none of whose calls
        could be written down, by its name; a function with a plain answer is asked about under
        that name, so nothing is said of its calls that were not written."""
        waiting = [
            (name, self.skipped(name) or why)
            for name, why in self.waits.items()
            if name not in self.ready
        ]
        written = set().union(*self.functions.values(), self.plain)
        unwritten = [
            (name, NOT_WRITTEN) for each, name in self.unwritten.items() if each not in written
        ]
        return waiting + unwritten
