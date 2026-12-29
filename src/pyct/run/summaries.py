"""The version tool in a run, which ``--llm rewrites`` switches on: the stuck moment's summaries
slot, what a version ask is about and gives back, and the provider that answers it.

The tool asks for a version of each called function an input recorded a run
of, between passes and with no stuck moment (``pyct.run.call_turns``). A call that answered None
or an object is asked about under its own name, such as ``re.match('a+b', _)``, and is a
function here as the rest are (``pyct.run.object_calls``).
At a stuck moment it asks nothing: it takes each ``no fork`` entry and hands
back what came of the functions the loss sites the entry names called
(``pyct.run.summary_outcomes``). An ask that got no answer is said; once an
answer leaves no token under the limit no version is asked for again this
run, the tool says it can ask no more, and the connection has said so. A
reply with no code block is said. The wait for the model pauses the run's
clock.

A reply's version is read and checked for its form (``pyct.run.version_form``),
then checked on the function's recorded runs and for an answer pyct follows
(``pyct.run.version_checks``). A version that fails a check is refused, said
with its reason, and a model's version is not asked for again this run (a refused kept
version is deleted and its function is asked about); one that passes both
comes into use, or is kept as checked when it cannot, and the latest input
that recorded a call of its function runs again, labeled ``rewrite``
(``pyct.run.call_turns``). A check whose child could not start, or that the
run's deadline ended, leaves the version unchecked, said.

A model's version that passes both checks is also written to the run's kept
versions (``pyct.run.kept_versions``), when it has any, under its function's
key. Before a function's ask, the version kept under its key is tried as a
reply's is, said ``from the cache``, and sends no ask: one that passes, or
whose check could not run, ends the function's turn; one a check refuses is
deleted, and the function is asked about. A kept version is tried after the
token limit stopped the asks too, once per function.

The summary line lists each function an ask was sent for or a kept version was
tried for, once, with its sites, where its version came from, and what came
of its last version (``SummaryState``): its version in use,
checked, dropped by an input, or timed out, out of use once the solver timed
out on a fork it made; failed, by a check or a reply with no code
block; unanswered; or unchecked, when the check could not run or the
deadline ended it. An ask the token limit refused sent nothing and leaves
that as it was.

``SummaryProvider`` and the ask's request and reply are declared in ``pyct.run.summary_asks``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from pyct.binding.bind import Seed
from pyct.config.llm import REWRITES_TOOL
from pyct.core.foundation.branch import Branch, Site
from pyct.intercept.model_code import Refused
from pyct.results.causes import WhyEntry
from pyct.results.llm_asks import (
    AskCost,
    SummaryState,
    Unanswered,
    VersionOrigin,
    VersionSummary,
    Why,
)
from pyct.results.record import InputRecord, Source, Stop
from pyct.results.source_files import SourceFiles
from pyct.run.call_summaries import AskedFunction
from pyct.run.call_turns import CallTurns
from pyct.run.kept_versions import KeptVersions, VersionKey, version_key
from pyct.run.notes import (
    AskSkipped,
    ReplyIgnored,
    VersionChecked,
    VersionNotUsed,
    VersionRead,
    VersionRefused,
    VersionSkipped,
)
from pyct.run.stuck import Handled, Kind, Moment, Running
from pyct.run.summary_asks import SummaryProvider, SummaryReply, SummaryRequest
from pyct.run.summary_outcomes import FunctionState, outcome
from pyct.run.target import Target, argument_checks
from pyct.run.tell import Told
from pyct.run.token_limit import TokenLimit
from pyct.run.version_checks import Ended, check_version
from pyct.run.version_form import compiled_version

__all__ = ["Summaries", "SummaryProvider", "SummaryReply", "SummaryRequest"]


@dataclass(frozen=True)
class VersionPlaces:
    """Where a version can live in a run: whether the run's inputs run in a process of their own,
    and the versions kept across runs, None for none."""

    isolated: Callable[[], bool]
    versions: KeptVersions | None = None


class Summaries:
    """The summaries tool for one run: each called function's state, by its name, and each call's
    that answered None or an object."""

    kind = Kind.SUMMARIES

    def __init__(
        self,
        provider: SummaryProvider,
        target: Target,
        told: Told,
        limit: TokenLimit | None = None,
        *,
        places: VersionPlaces,
    ) -> None:
        self.provider = provider
        self.target = target
        self.told = told
        self.limit = TokenLimit() if limit is None else limit
        # whether the run's inputs run in a process of their own
        self.isolated = places.isolated
        self.versions = places.versions
        self.functions: dict[str, FunctionState] = {}
        # each function skipped with no ask, or whose version is not used, with each reason, said
        # this run
        self.said_once: set[VersionSkipped | VersionNotUsed] = set()
        # the files the asks read code from, each parsed once this run
        self.files = SourceFiles()
        # each function's key among the kept versions, worked out once this run
        self.keys: dict[str, VersionKey] = {}
        # the functions the inputs recorded runs of, each asked about once per run
        self.calls = CallTurns(self)
        # the inputs, by their numbers in the run, to run again once the turns end
        self.again: list[int] = []

    @property
    def can_ask(self) -> bool:
        """Whether summaries may still ask this run: false once the run's token limit is
        reached, by any tool's ask."""
        return not self.limit.reached

    @property
    def can_turn(self) -> bool:
        """Whether a turn between passes can still give a function a version: while summaries
        can ask, and after that while a waiting function's kept version was not looked up."""
        return self.can_ask or (self.versions is not None and bool(self.calls.due()))

    def take(self, entries: tuple[WhyEntry, ...], moment: Moment) -> Handled:
        """Ask nothing; ``took``, ``gave up`` or ``skipped`` each entry by what came of the
        functions its loss sites called (``pyct.run.summary_outcomes.outcome``)."""
        return Handled(tuple(outcome(entry, self.calls.came) for entry in entries), asked=False)

    def waiting(self, moment: Moment) -> bool:
        """No function waits on a moment: each is asked about between passes."""
        return False

    def between(self, run: Running) -> None:
        """Give each function due its turn before the next pass (``CallTurns.between``)."""
        self.calls.between(run)

    def asked(
        self, function: AskedFunction, state: FunctionState, request: SummaryRequest, run: Running
    ) -> None:
        """Send the ask about a function, the clock paused for its wait, and read and check its
        reply."""
        started = time.monotonic()
        answer = self.provider.summarize(request)
        run.pause(time.monotonic() - started)
        if isinstance(answer, Unanswered):
            self._unanswered(state, answer)
            return
        self._sent(state, answer.cost)
        if answer.ignored is not None:
            state.last = SummaryState.FAILED
            self.told.note(ReplyIgnored(REWRITES_TOOL, answer.ignored))
            return
        self._tried(function, state, answer.code, run, request.not_shown)

    def from_cache(self, function: AskedFunction, run: Running) -> bool:
        """Try the function's kept version as a reply's version is tried: whether it settled the
        function's turn, by passing the checks or by a check that could not run. One the checks
        refuse is deleted, and its function is asked about."""
        key = self.key_of(function)
        if key is None or self.versions is None:
            return False
        version = self.versions.read(key)
        if version is None:
            return False
        state = FunctionState(function.name, key, origin=VersionOrigin.CACHE)
        self.functions[state.name] = state
        self._tried(function, state, version, run, 0)
        if state.last is not SummaryState.FAILED:
            return True
        self.versions.forget(key, version)
        return False

    def key_of(self, function: AskedFunction) -> VersionKey | None:
        """The function's key among the kept versions, None when the run keeps none."""
        if self.versions is None:
            return None
        if function.name not in self.keys:
            self.keys[function.name] = version_key(function, self.files)
        return self.keys[function.name]

    def say_once(self, note: VersionSkipped | VersionNotUsed) -> None:
        """A note said the first time this run it comes, for its function and reason."""
        if note not in self.said_once:
            self.said_once.add(note)
            self.told.note(note)

    def _tried(
        self,
        function: AskedFunction,
        state: FunctionState,
        text: str,
        run: Running,
        not_shown: int,
    ) -> None:
        """The version's text, from a reply or kept across runs, read, its form checked, then
        checked on the function's runs, those its request showed and the ``not_shown`` it did not,
        and for an answer pyct follows: kept when it passes, said with ``not_shown``, else refused,
        said with its reason. A check that could not run, or that the run's deadline ended, leaves
        the version unchecked."""
        name = function.name
        file = f"<version {name}>"
        code = compiled_version(text, file)
        if isinstance(code, Refused):
            self._refused(state, code.reason)
            return
        self.told.note(VersionRead(name, text))
        failed = check_version(code, function.runs, function.written_name, run.bounds.until)
        if isinstance(failed, Ended):
            state.last = SummaryState.UNCHECKED
            self.told.note(VersionSkipped(name, failed.reason))
            return
        if failed is not None:
            self._refused(state, failed)
            return
        state.checked_on = len(function.runs)
        state.version = text
        self.told.note(VersionChecked(name, len(function.runs), not_shown, state.origin))
        self._kept_across_runs(state, text)
        state.last = self.calls.kept(function, text, file, code)

    def _kept_across_runs(self, state: FunctionState, text: str) -> None:
        """A model's version that passed the checks, kept under its function's key when the run
        keeps versions; a kept one is there already."""
        if (
            state.origin is VersionOrigin.MODEL
            and self.versions is not None
            and state.key is not None
        ):
            self.versions.keep(state.key, text)

    def run_again(self, run: Running) -> None:
        """Run again the inputs the versions put in use since the last time recorded calls of
        their functions, each once, in run order, labeled ``rewrite``. With none waiting, as at
        most passes, it reads nothing."""
        if not self.again:
            return
        again, self.again = self.again, []
        _run_again(run, again, self.target)

    def heard(self, record: InputRecord, number: int) -> None:
        """An input the run kept as its input ``number``, which the functions' turns hear
        (``pyct.run.call_turns``)."""
        self.calls.heard(record, number)

    def timed_out(self, fork: Branch) -> tuple[str, ...]:
        """Take out of use each version in use that made the fork the solver timed out on
        (``CallTurns.timed_out``)."""
        return self.calls.timed_out(fork)

    def close(self) -> None:
        """The run ends: each function with no run to ask about is said skipped, and no version of
        its is in use any more."""
        for name, why in self.calls.functions.never_ready():
            self.say_once(VersionSkipped(name, why))
        self.calls.in_use.close()

    def _refused(self, state: FunctionState, reason: str) -> None:
        """A refused version, said. A model's version is not asked for again this run; a kept
        version is deleted by ``from_cache``, and its function is asked about."""
        state.last = SummaryState.FAILED
        self.told.note(VersionRefused(state.name, reason, state.origin))

    def _unanswered(self, state: FunctionState, answer: Unanswered) -> None:
        """An ask that got no answer, said and kept for its function; one the token limit refused
        left no request, and once the limit is reached no tool asks again."""
        if answer.why is Why.LIMIT:
            self.limit.reach()
            return
        self._sent(state, answer.cost)
        state.last = SummaryState.UNANSWERED
        self.told.note(AskSkipped(REWRITES_TOOL, answer.reason))

    def _sent(self, state: FunctionState, cost: AskCost) -> None:
        """The function's state kept once an ask for it was sent, and no version checked until its
        answer is; an answer that leaves no token under the limit reaches the run's limit."""
        self.functions[state.name] = state
        state.checked_on = None
        self.limit.heard(cost)

    def states(self) -> tuple[VersionSummary, ...]:
        """Each function an ask was sent for or a kept version was tried for, in the order
        recorded, as the summary line lists it: with its sites in code order, what came of its
        last version and where that version came from."""
        return tuple(
            VersionSummary(
                name,
                tuple(sorted(self.calls.functions.sites[name], key=_in_code_order)),
                state.last,
                state.checked_on,
                state.version,
                state.origin,
            )
            for name, state in self.functions.items()
        )


def _in_code_order(site: Site) -> tuple[str, int, int]:
    return (site.file, site.line, site.col)


def _run_again(run: Running, numbers: list[int], target: Target) -> None:
    """Run again each input ``numbers`` names, by its number in the run, from 1, once, in run
    order, labeled ``rewrite``, with no plan, so that each version in use gives the solver its
    forks. Stops once one meets a stop."""
    checks = argument_checks(target)
    for number in sorted(set(numbers)):
        args = run.records[number - 1].args
        if isinstance(run.run_input(Seed.of(args, checks, target.home), Source.REWRITE), Stop):
            return
