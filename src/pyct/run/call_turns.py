"""The called functions' turns in a run's summaries tool, and the versions in use.

Before each pass picks a fork, the tool asks about each function an input
recorded a run of that had no turn this run, one at a time, in the order
recorded, with no stuck moment (``pyct.run.call_summaries``). A call that answered None or an
object has its turn under its own name (``pyct.run.object_calls``). Decision
llm-summaries-ask-about-a-piece-once-an-input-recorded-a-run-of-it. While
the run's inputs run in pyct's own process no version could come into use,
so a function gets no ask and no kept version is read, said once in the run.
A turn first tries the function's version kept across runs, then sends its
ask through the summaries tool (`pyct.run.summaries.Summaries`), which reads
and checks the reply. Once the token limit is reached, a function a turn
comes to tries only its kept version, once in the run, and waits unsaid when
none serves it.

A version that passed both checks comes into use from the next input on, in
core's table of versions in use (`pyct.core.entry.calls_in_use`), when the
run's inputs run in a process of their own and a version can stand for
every answer its runs recorded (`pyct.core.entry.in_use.stands_for`), each run that changed
a list or dict aside; else
it is kept as checked, and why is said once. A version of a call that answered None or an
object is in use under the call's name, and says only which of the two each
such call gives. Once it is in use, the latest input that recorded a call of
its function runs again after the turn, labeled ``rewrite``. An input that
dropped a version takes it out of use at every call site of its function,
said with why, deletes its entry among the
versions kept across runs, and its function is not asked about again this
run. Once the run's inputs run in pyct's own process, each version in use
goes out of use and is kept as checked, said once for each function. At the
first solver timeout on a fork a version in use made, the version goes out of
use at every call site of its function for the rest of the run, said with the
fork's site; it is slow there, not wrong, so its kept entry stays and its
function is not asked about again this run.
"""

from __future__ import annotations

import json
import os
import types
from collections.abc import Callable, Sequence
from typing import Protocol

from pyct.core.entry import losses
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse, answer_kind, stands_for
from pyct.core.entry.losses import ANSWER
from pyct.core.foundation.branch import Branch, DropReason, Site, VersionDrop
from pyct.results.llm_asks import SummaryState
from pyct.results.record import InputRecord
from pyct.results.source_files import SourceFiles
from pyct.run.call_summaries import (
    AskedFunction,
    CalledFunctions,
    asked_function,
    call_request,
    skipped_because,
)
from pyct.run.kept_versions import KeptVersions, VersionKey
from pyct.run.model_runs import CANNOT_FORK, can_fork
from pyct.run.notes import VersionDropped, VersionNotUsed, VersionSkipped
from pyct.run.object_calls import ObjectCalls
from pyct.run.stuck import Outcome, Running, going
from pyct.run.summary_asks import SummaryRequest
from pyct.run.summary_outcomes import FunctionState
from pyct.run.tell import Told
from pyct.run.token_limit import TokenLimit
from pyct.run.version_checks import CompleteRun, written_call
from pyct.run.version_runner import VersionRunner, VersionText

# why a version is not used: the run's inputs run in pyct's own process
IN_PYCT_S_PROCESS = "inputs run in pyct's own process"
# the states of a function whose version is kept
_KEPT = (SummaryState.IN_USE, SummaryState.CHECKED)


class Asking(Protocol):
    """What a function's turn uses of the summaries tool: each state an ask was sent for, where
    its notes are said, the run's token limit, the files the asks read code from, whether the
    run's inputs run in a process of their own, the inputs to run again after the turn, whether
    a turn can still give a function a version, the versions kept across runs, a note said once,
    the function's key and kept version, and the ask itself."""

    functions: dict[str, FunctionState]
    told: Told
    limit: TokenLimit
    files: SourceFiles
    isolated: Callable[[], bool]
    again: list[int]
    versions: KeptVersions | None

    @property
    def can_turn(self) -> bool: ...

    def say_once(self, note: VersionSkipped | VersionNotUsed) -> None: ...

    def key_of(self, function: AskedFunction) -> VersionKey | None: ...

    def from_cache(self, function: AskedFunction, run: Running) -> bool: ...

    def asked(
        self, function: AskedFunction, state: FunctionState, request: SummaryRequest, run: Running
    ) -> None: ...


class VersionsInUse:
    """A run's versions in use, by their functions' names, each in core's table until `close`,
    with the name a call of each function is written by, such as ``int.__pow__``."""

    def __init__(self) -> None:
        self.written: dict[str, str] = {}

    def use(self, text: VersionText, code: types.CodeType, written: str) -> None:
        """Put the version in use from the next input on: its text, which names its function, and
        its code as pyct's process compiled it."""
        # loaded here, in pyct's own process, so that each forked input has it
        losses.load_calls_in_use()
        self.written[text.name] = written
        VERSIONS_IN_USE[text.name] = VersionInUse(VersionRunner(code, text, os.getpid()))

    def stop(self, name: str) -> None:
        """Take the version of the function ``name`` out of use from the next input on."""
        self.written.pop(name, None)
        VERSIONS_IN_USE.pop(name, None)

    def close(self) -> None:
        """Take each of the run's versions out of core's table, as the run ends."""
        for name in self.written:
            VERSIONS_IN_USE.pop(name, None)
        self.written.clear()


class CallTurns:
    """The functions the run's inputs recorded runs of, each one's turn, and the versions in
    use."""

    def __init__(self, tool: Asking) -> None:
        self.tool = tool
        self.functions = CalledFunctions(objects=ObjectCalls(tool.files))
        self.in_use = VersionsInUse()
        # the functions a turn came to this run, each once: its kept version looked up, or it was
        # skipped before the lookup
        self.looked: set[str] = set()

    def due(self) -> list[str]:
        """The functions whose turn has not come: those that waited for it and whose kept version
        was not looked up. Past the token limit a function no kept version serves leaves this list
        and stays in `functions.waiting()`, so it gets no second turn."""
        return [name for name in self.functions.waiting() if name not in self.looked]

    def between(self, run: Running) -> None:
        """Give each due function its turn, one at a time, in the order recorded, while a turn can
        still give a function a version and the run goes on."""
        for name in self.due():
            if not self.tool.can_turn or not going(run):
                return
            self._turn(name, run)

    def _turn(self, name: str, run: Running) -> None:
        """A function's turn: skipped and said, its kept version used, or asked about. Once the
        token limit is reached, a function no kept version serves waits, unsaid."""
        tool = self.tool
        self.looked.add(name)
        if not tool.isolated():
            self._skipped(VersionNotUsed(name, IN_PYCT_S_PROCESS))
            return
        function = asked_function(name, run.records)
        reason = self.functions.skipped(name) or skipped_because(function)
        if reason is not None or not can_fork():
            self._skipped(VersionSkipped(name, reason or CANNOT_FORK))
            return
        if tool.from_cache(function, run):
            self.functions.turned.add(name)
        elif not tool.limit.reached:
            self.functions.turned.add(name)
            request = call_request(function, tool.files)
            tool.asked(function, FunctionState(name, tool.key_of(function)), request, run)

    def _skipped(self, note: VersionSkipped | VersionNotUsed) -> None:
        """A function no version can serve at its turn: the turn ends, said once, while the token
        limit is not reached; else it waits, unsaid."""
        if not self.tool.limit.reached:
            self.functions.turned.add(note.function)
            self.tool.say_once(note)

    def kept(
        self, function: AskedFunction, text: str, file: str, code: types.CodeType
    ) -> SummaryState:
        """A function's version that passed both checks, from its text, its code objects' file
        name and its code: in use when it can be, the input of the function's latest recorded
        run kept to run again, else kept as checked and said with why."""
        tool = self.tool
        reason = IN_PYCT_S_PROCESS if not tool.isolated() else _unused_because(function)
        if reason is not None:
            tool.say_once(VersionNotUsed(function.name, reason))
            return SummaryState.CHECKED
        version = VersionText(text, function.name, file)
        self.in_use.use(version, code, function.written_name)
        tool.again.append(function.runs[-1].number)
        return SummaryState.IN_USE

    def heard(self, record: InputRecord, number: int) -> None:
        """An input the run kept as its input ``number``: each function it first recorded a run
        of is noted; each version in use its record says was dropped goes out of use, said with
        why; then, once the run's inputs run in pyct's own process, each version still in use
        goes out of use, kept as checked."""
        self.functions.heard(record)
        for drop in record.drops:
            if drop.name in self.in_use.written:
                self._dropped(drop, record, number)
        self.fell_back()

    def _dropped(self, drop: VersionDrop, record: InputRecord, number: int) -> None:
        """The version the input ``number`` dropped: out of use at every call site of its
        function, said with why, and its kept entry deleted."""
        called = self.in_use.written[drop.name]
        self.in_use.stop(drop.name)
        state = self.tool.functions[drop.name]
        state.last = SummaryState.DROPPED
        if self.tool.versions is not None and state.key is not None and state.version is not None:
            self.tool.versions.forget(state.key, state.version)
        reason = dropped_because(drop, record, called)
        self.tool.told.note(VersionDropped(drop.name, number, reason))

    def timed_out(self, fork: Branch) -> tuple[str, ...]:
        """Each version still in use that made the fork the solver timed out on: out of use at
        every call site of its function, said with the fork's site, its kept entry left as it
        is. The names of their functions, in order."""
        names = tuple(name for name in sorted(fork.versions) if name in self.in_use.written)
        reason = timed_out_because(fork.site)
        for name in names:
            self.in_use.stop(name)
            self.tool.functions[name].last = SummaryState.TIMED_OUT
            self.tool.told.note(VersionNotUsed(name, reason))
        return names

    def fell_back(self) -> None:
        """Once the run's inputs run in pyct's own process, each version still in use goes out of
        use, kept as checked, said once for each function."""
        if not self.in_use.written or self.tool.isolated():
            return
        for name in sorted(self.in_use.written):
            self.in_use.stop(name)
            self.tool.functions[name].last = SummaryState.CHECKED
            self.tool.say_once(VersionNotUsed(name, IN_PYCT_S_PROCESS))

    def came(self, site: Site | None) -> Outcome:
        """What came of the function the loss site at ``site`` called: ``took`` once its version
        was checked, ``skipped`` while it, or with no site any function, waits for its turn,
        ``gave up`` else."""
        waiting = self.functions.waiting()
        if site is None:
            return Outcome.SKIPPED if waiting else Outcome.GAVE_UP
        name = self.functions.calling(site)
        if name is None:
            return Outcome.GAVE_UP
        if name in waiting:
            return Outcome.SKIPPED
        state = self.tool.functions.get(name)
        if state is not None and state.last in _KEPT:
            return Outcome.TOOK
        return Outcome.GAVE_UP


def dropped_because(drop: VersionDrop, record: InputRecord, called: str) -> str:
    """Why an input dropped a version, in plain words: it ran past its time limit, or the call it
    was dropped on, written as Python writes it with ``called``, and its answer and the version's
    answer or the type of what it raised, or the argument it changed and the version's copy."""
    if drop.reason is DropReason.TIMEOUT:
        return "ran past its time limit"
    call = _dropped_call(drop, record, called)
    if drop.argument is not None:
        return (
            f"{call} changed argument {drop.argument} to {drop.value}, "
            f"the version changed it to {drop.got}"
        )
    if drop.reason is DropReason.RAISED:
        return f"{call} was {drop.value}, the version raised {drop.got}"
    return f"{call} was {drop.value}, the version gave {drop.got}"


def timed_out_because(site: Site) -> str:
    """Why a version is not used once the solver timed out on a fork it made at ``site``."""
    return f"the solver timed out on a fork it made at {site.file}:{site.line}:{site.col}"


def _dropped_call(drop: VersionDrop, record: InputRecord, called: str) -> str:
    """The call a drop names by its run's position among the input's recorded runs of its site,
    as Python writes it, such as ``bin(12)``; ``bin(...)`` when the input recorded no run there.
    A call whose version is in use under its name is named so, with its values, such as
    ``re.match('a+b', _) with ('aab')``, its position among the runs of that name."""
    # a call's name has its arguments in parentheses, a function's name none
    if "(" in drop.name:
        runs = [each for each in record.losses if (each.site, each.call) == (drop.site, drop.name)]
        start = f"{drop.name} with "
    else:
        runs = [each for each in record.losses if each.site == drop.site and each.unfit is None]
        start = called
    if drop.run is None or not 0 <= drop.run < len(runs):
        return f"{start}(...)"
    return start + written_call("", runs[drop.run].going_in)


def _unused_because(function: AskedFunction) -> str | None:
    """Why a checked version could not come into use by what it is a version of, or None. One of
    a call that answered None or an object says only which of the two, so no kind of answer
    keeps it out."""
    return None if function.takes is not None else kinds_unused_because(function.runs)


def kinds_unused_because(runs: Sequence[CompleteRun]) -> str | None:
    """Why a checked version could not come into use by what its runs recorded, or None when it
    could: an answer one of them that changed no list or dict recorded is one a version cannot
    stand for."""
    for each in runs:
        if each.run.arguments:
            continue
        kind = _kind(each.run.answer)
        if kind is not None:
            return f"{ANSWER} is {kind}"
    return None


def _kind(text: str) -> str | None:
    """What a recorded answer's JSON text holds, in plain words (`answer_kind`), when a version
    cannot stand for it, and ``unreadable`` for text JSON does not read; else None."""
    try:
        value = json.loads(text)
    except ValueError:
        return "unreadable"
    return None if stands_for(value) else answer_kind(value)
