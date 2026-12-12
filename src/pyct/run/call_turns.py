"""The called functions' turns in a run's summaries tool.

Before each pass picks a fork, the tool asks about each function an input
recorded a run of that had no turn this run, one at a time, in the order
recorded, with no stuck moment (``pyct.run.call_summaries``). Decision
llm-summaries-ask-about-a-piece-once-an-input-recorded-a-run-of-it. While
the run's inputs run in pyct's own process no version could come into use,
so a function gets no ask, said once in the run. A turn sends its ask
through the summaries tool (`pyct.run.summaries.Summaries`), which reads and
checks the reply.

A version that passed both checks is kept as checked. When the run's inputs
run in pyct's own process, or an answer its runs recorded is not an int,
float, str or bool, why it could not come into use is said once.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Protocol

from pyct.core.entry.losses import ANSWER
from pyct.core.foundation.branch import Site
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
from pyct.run.notes import VersionNotUsed, VersionSkipped
from pyct.run.stuck import Outcome, Running, going
from pyct.run.summary_asks import SummaryRequest
from pyct.run.summary_outcomes import FunctionState
from pyct.run.token_limit import TokenLimit
from pyct.run.version_checks import CompleteRun

# why a function is not asked about: no run of it is recorded
NO_RECORDED_RUN = "no recorded run"
# why a version is not used: the run's inputs run in pyct's own process
IN_PYCT_S_PROCESS = "inputs run in pyct's own process"
# the states of a function whose version is kept
_KEPT = (SummaryState.IN_USE, SummaryState.CHECKED)
# each other kind a value's JSON text reads as, in plain words
_OTHER_KINDS: dict[type, str] = {list: "a list", dict: "a dict", type(None): "None"}


class Asking(Protocol):
    """What a function's turn uses of the summaries tool: each state an ask was sent for, the run's
    token limit, the files the asks read code from, whether the run's inputs run in a process of
    their own, a note said once, the ask itself, and a site's place as an ask names it."""

    functions: dict[str, FunctionState]
    limit: TokenLimit
    files: SourceFiles
    isolated: Callable[[], bool]

    def say_once(self, note: VersionSkipped | VersionNotUsed) -> None: ...

    def asked(
        self, function: AskedFunction, state: FunctionState, request: SummaryRequest, run: Running
    ) -> None: ...

    def place(self, site: Site) -> str: ...


class CallTurns:
    """The functions the run's inputs recorded runs of, and each one's turn."""

    def __init__(self, tool: Asking) -> None:
        self.tool = tool
        self.functions = CalledFunctions()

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

    def kept(self, function: AskedFunction) -> SummaryState:
        """A function's version that passed both checks: kept as checked, and, when it could not
        come into use, said with why."""
        tool = self.tool
        reason = IN_PYCT_S_PROCESS if not tool.isolated() else kinds_unused_because(function.runs)
        if reason is not None:
            tool.say_once(VersionNotUsed(function.name, reason))
        return SummaryState.CHECKED

    def heard(self, record: InputRecord) -> None:
        """An input the run kept: each function it first recorded a run of is noted."""
        self.functions.heard(record)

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
