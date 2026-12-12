"""The called functions' turns in a run's summaries tool, and the versions in use.

Before each pass picks a fork, the tool asks about each function an input
recorded a run of that had no turn this run, one at a time, in the order
recorded, with no stuck moment (``pyct.run.call_summaries``). Decision
llm-summaries-ask-about-a-piece-once-an-input-recorded-a-run-of-it. While
the run's inputs run in pyct's own process no version could come into use,
so a function gets no ask, said once in the run. A turn sends its ask
through the summaries tool (`pyct.run.summaries.Summaries`), which reads and
checks the reply.

A version that passed both checks comes into use from the next input on, in
core's table of versions in use (`pyct.core.entry.calls_in_use`), when the
run's inputs run in a process of their own and every answer its runs
recorded is an int, float, str or bool; else it is kept as checked, and why
is said once. Once it is in use, the latest input that recorded a call of
its function runs again after the turn, labeled ``summary``. An input that
dropped a version takes it out of use at every call site of its function,
said with why, and its function is not asked about again this run. Once the
run's inputs run in pyct's own process, each version in use goes out of use
and is kept as checked, said once for each function.
"""

from __future__ import annotations

import json
import os
import types
from collections.abc import Callable, Sequence
from typing import Protocol

from pyct.core.entry import losses
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse
from pyct.core.entry.losses import ANSWER
from pyct.core.foundation.branch import DropReason, Site, VersionDrop
from pyct.results.llm_asks import SummaryState
from pyct.results.record import InputRecord
from pyct.results.source_files import SourceFiles
from pyct.run.call_summaries import (
    ANSWERS,
    AskedFunction,
    CalledFunctions,
    asked_function,
    call_request,
    skipped_because,
)
from pyct.run.model_runs import CANNOT_FORK, can_fork
from pyct.run.notes import VersionDropped, VersionNotUsed, VersionSkipped
from pyct.run.stuck import Outcome, Running, going
from pyct.run.summary_asks import SummaryRequest
from pyct.run.summary_outcomes import FunctionState
from pyct.run.tell import Told
from pyct.run.token_limit import TokenLimit
from pyct.run.version_checks import VERSION_SECONDS, CompleteRun, written_call
from pyct.run.version_runner import VersionRunner, VersionText

# why a function is not asked about: no run of it is recorded
NO_RECORDED_RUN = "no recorded run"
# why a version is not used: the run's inputs run in pyct's own process
IN_PYCT_S_PROCESS = "inputs run in pyct's own process"
# the states of a function whose version is kept
_KEPT = (SummaryState.IN_USE, SummaryState.CHECKED)
# each other kind a value's JSON text reads as, in plain words
_OTHER_KINDS: dict[type, str] = {list: "a list", dict: "a dict", type(None): "None"}


class Asking(Protocol):
    """What a function's turn uses of the summaries tool: each state an ask was sent for, where
    its notes are said, the run's token limit, the files the asks read code from, whether the
    run's inputs run in a process of their own, the inputs to run again after the turn, a note
    said once, the ask itself, and a site's place as an ask names it."""

    functions: dict[str, FunctionState]
    told: Told
    limit: TokenLimit
    files: SourceFiles
    isolated: Callable[[], bool]
    again: list[int]

    def say_once(self, note: VersionSkipped | VersionNotUsed) -> None: ...

    def asked(
        self, function: AskedFunction, state: FunctionState, request: SummaryRequest, run: Running
    ) -> None: ...

    def place(self, site: Site) -> str: ...


class VersionsInUse:
    """A run's versions in use, by their functions' names, each in core's table until `close`,
    with the name a call of each function is written by, such as ``int.__pow__``."""

    def __init__(self) -> None:
        self.called: dict[str, str] = {}

    def use(self, text: VersionText, code: types.CodeType, called: str) -> None:
        """Put the version in use from the next input on: its text, which names its function, and
        its code as pyct's process compiled it."""
        # loaded here, in pyct's own process, so that each forked input has it
        losses.load_calls_in_use()
        self.called[text.name] = called
        VERSIONS_IN_USE[text.name] = VersionInUse(VersionRunner(code, text, os.getpid()))

    def stop(self, name: str) -> None:
        """Take the version of the function ``name`` out of use from the next input on."""
        self.called.pop(name, None)
        VERSIONS_IN_USE.pop(name, None)

    def close(self) -> None:
        """Take each of the run's versions out of core's table, as the run ends."""
        for name in self.called:
            VERSIONS_IN_USE.pop(name, None)
        self.called.clear()


class CallTurns:
    """The functions the run's inputs recorded runs of, each one's turn, and the versions in
    use."""

    def __init__(self, tool: Asking) -> None:
        self.tool = tool
        self.functions = CalledFunctions()
        self.in_use = VersionsInUse()

    def between(self, run: Running) -> None:
        """Ask about each function an input recorded a run of that had no turn this run, one at
        a time, in the order recorded, until the token limit is reached or the run is no longer
        going."""
        for name in self.functions.waiting():
            if self.tool.limit.reached or not going(run):
                return
            self.functions.turned.add(name)
            self._turn(name, run)

    def _turn(self, name: str, run: Running) -> None:
        """A function's one turn this run: skipped and said, or asked about."""
        tool = self.tool
        if not tool.isolated():
            tool.say_once(VersionNotUsed(name, IN_PYCT_S_PROCESS))
            return
        function = asked_function(name, self.functions.sites[name], run.records)
        reason = NO_RECORDED_RUN if function is None else skipped_because(function)
        if function is None or reason is not None or not can_fork():
            tool.say_once(VersionSkipped(name, reason or CANNOT_FORK))
            return
        request = call_request(function, tool.place(function.sites[0]), tool.files)
        tool.asked(function, FunctionState(name), request, run)

    def kept(
        self, function: AskedFunction, text: str, file: str, code: types.CodeType
    ) -> SummaryState:
        """A function's version that passed both checks, from its text, its code objects' file
        name and its code: in use when it can be, the input of the function's latest recorded
        run kept to run again, else kept as checked and said with why."""
        tool = self.tool
        reason = IN_PYCT_S_PROCESS if not tool.isolated() else kinds_unused_because(function.runs)
        if reason is not None:
            tool.say_once(VersionNotUsed(function.name, reason))
            return SummaryState.CHECKED
        version = VersionText(text, function.name, file, VERSION_SECONDS)
        self.in_use.use(version, code, function.called)
        tool.again.append(function.runs[-1].number)
        return SummaryState.IN_USE

    def heard(self, record: InputRecord, number: int) -> None:
        """An input the run kept as its input ``number``: each function it first recorded a run
        of is noted; each version in use its record says was dropped goes out of use, said with
        why; then, once the run's inputs run in pyct's own process, each version still in use
        goes out of use, kept as checked."""
        self.functions.heard(record)
        for drop in record.drops:
            if drop.name in self.in_use.called:
                self._dropped(drop, record, number)
        self.fell_back()

    def _dropped(self, drop: VersionDrop, record: InputRecord, number: int) -> None:
        """The version the input ``number`` dropped: out of use at every call site of its
        function, said with why."""
        called = self.in_use.called[drop.name]
        self.in_use.stop(drop.name)
        self.tool.functions[drop.name].last = SummaryState.DROPPED
        reason = dropped_because(drop, record, called)
        self.tool.told.note(VersionDropped(drop.name, number, reason))

    def fell_back(self) -> None:
        """Once the run's inputs run in pyct's own process, each version still in use goes out of
        use, kept as checked, said once for each function."""
        if not self.in_use.called or self.tool.isolated():
            return
        for name in sorted(self.in_use.called):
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
    was dropped on, written as Python writes it with ``called``, its answer, and the version's
    answer or the type of what it raised."""
    if drop.reason is DropReason.TIMEOUT:
        return "ran past its time limit"
    call = _dropped_call(drop, record, called)
    if drop.reason is DropReason.RAISED:
        return f"{call} was {drop.value}, the version raised {drop.got}"
    return f"{call} was {drop.value}, the version gave {drop.got}"


def _dropped_call(drop: VersionDrop, record: InputRecord, called: str) -> str:
    """The call a drop names by its run's position among the input's recorded runs of its site,
    as Python writes it, such as ``bin(12)``; ``bin(...)`` when the input recorded no run
    there."""
    runs = [each for each in record.losses if each.site == drop.site]
    if drop.run is None or not 0 <= drop.run < len(runs):
        return f"{called}(...)"
    return written_call(called, runs[drop.run].going_in)


def kinds_unused_because(runs: Sequence[CompleteRun]) -> str | None:
    """Why a checked version could not come into use by what its runs recorded, or None when it
    could: an answer one of them recorded is not an int, float, str or bool."""
    for each in runs:
        kind = _kind(each.run.answer)
        if kind is not None:
            return f"{ANSWER} is {kind}"
    return None


def _kind(text: str) -> str | None:
    """What a recorded value's JSON text holds, in plain words, when it is not an int, float,
    str or bool: ``a list``, ``a dict`` or ``None``, and ``unreadable`` for text JSON does not
    read; None when it is one of those four."""
    try:
        value = json.loads(text)
    except ValueError:
        return "unreadable"
    if isinstance(value, ANSWERS):
        return None
    return _OTHER_KINDS[type(value)]
