"""The summaries tool in a run: the stuck moment's summaries slot, what a summaries ask is about
and gives back, and the provider that answers it.

Before each pass picks a fork, the tool asks for a version of each called
function an input recorded a run of, once per run, in the order recorded,
with no stuck moment (``pyct.run.call_turns``). Decision
llm-summaries-ask-about-a-piece-once-an-input-recorded-a-run-of-it.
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
with its reason, and not asked for again this run; one that passes both
comes into use, or is kept as checked when it cannot, and the latest input
that recorded a call of its function runs again, labeled ``summary``
(``pyct.run.call_turns``). A check whose child could not start, or that the
run's deadline ended, leaves the version unchecked, said.

The summary line lists each function an ask was sent for, at its first site,
with what came of its last ask sent (``SummaryState``): its version in use,
checked, or dropped by an input; failed, by a check or a reply with no code
block; unanswered; or unchecked, when the check could not run or the
deadline ended it. An ask the token limit refused sent nothing and leaves
that as it was.

``SummaryProvider`` and the ask's request and reply are declared in ``pyct.run.summary_asks``.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from pyct.binding.bind import Seed
from pyct.config.llm import SUMMARIES_TOOL
from pyct.core.entry.losses import ANSWER
from pyct.core.foundation.branch import Site
from pyct.intercept.model_code import Refused
from pyct.results.causes import WhyEntry
from pyct.results.llm_asks import AskCost, SiteSummary, SummaryState, Unanswered, Why
from pyct.results.record import InputRecord, Source, Stop
from pyct.results.source_files import SourceFiles
from pyct.run.call_summaries import AskedFunction
from pyct.run.call_turns import CallTurns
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


class Summaries:
    """The summaries tool for one run: each called function's state, by its name."""

    kind = Kind.SUMMARIES

    def __init__(
        self,
        provider: SummaryProvider,
        target: Target,
        told: Told,
        limit: TokenLimit | None = None,
        *,
        isolated: Callable[[], bool],
    ) -> None:
        self.provider = provider
        self.target = target
        self.told = told
        self.limit = TokenLimit() if limit is None else limit
        # whether the run's inputs run in a process of their own
        self.isolated = isolated
        self.functions: dict[str, FunctionState] = {}
        # each function skipped with no ask, or whose version is not used, with each reason, said
        # this run
        self.said_once: set[VersionSkipped | VersionNotUsed] = set()
        # the files the asks read code from, each parsed once this run
        self.files = SourceFiles()
        # the functions the inputs recorded runs of, each asked about once per run
        self.calls = CallTurns(self)
        # the inputs, by their numbers in the run, to run again once the turns end
        self.again: list[int] = []

    @property
    def can_ask(self) -> bool:
        """Whether summaries may still ask this run: false once the run's token limit is
        reached, by any tool's ask."""
        return not self.limit.reached

    def take(self, entries: tuple[WhyEntry, ...], moment: Moment) -> Handled:
        """Ask nothing; ``took``, ``gave up`` or ``skipped`` each entry by what came of the
        functions its loss sites called (``pyct.run.summary_outcomes.outcome``)."""
        return Handled(tuple(outcome(entry, self.calls.came) for entry in entries), asked=False)

    def waiting(self, moment: Moment) -> bool:
        """No function waits on a moment: each is asked about between passes."""
        return False

    def between(self, run: Running) -> None:
        """Ask about each function an input recorded a run of that had no turn this run, one at
        a time, in the order recorded, until the token limit is reached or the run is no longer
        going (``pyct.run.call_turns``)."""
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
            self.told.note(ReplyIgnored(SUMMARIES_TOOL, answer.ignored))
            return
        self._tried(function, state, answer, run, request.not_shown)

    def say_once(self, note: VersionSkipped | VersionNotUsed) -> None:
        """A note said the first time this run it comes, for its function and reason."""
        if note not in self.said_once:
            self.said_once.add(note)
            self.told.note(note)

    def _tried(
        self,
        function: AskedFunction,
        state: FunctionState,
        reply: SummaryReply,
        run: Running,
        hidden: int,
    ) -> None:
        """The reply's version read, its form checked, then checked on the function's runs,
        those its request showed and the ``hidden`` it did not, and for an answer pyct follows:
        kept when it passes, said with ``hidden``, else refused, said with its reason. A check
        that could not run, or that the run's deadline ended, leaves the version unchecked."""
        state.version = reply.code
        name = function.name
        file = f"<version {name}>"
        code = compiled_version(reply.code, file)
        if isinstance(code, Refused):
            self._refused(state, code.reason)
            return
        self.told.note(VersionRead(name, reply.code))
        failed = check_version(code, function.runs, function.called, run.bounds.until)
        if isinstance(failed, Ended):
            state.last = SummaryState.UNCHECKED
            self.told.note(VersionSkipped(name, failed.reason))
            return
        if failed is not None:
            self._refused(state, failed)
            return
        state.checked_on = len(function.runs)
        self.told.note(VersionChecked(name, len(function.runs), hidden))
        state.last = self.calls.kept(function, reply.code, file, code)

    def run_again(self, run: Running) -> None:
        """Run again the inputs the versions put in use since the last time recorded calls of
        their functions, each once, in run order, labeled ``summary``. With none waiting, as at
        most passes, it reads nothing."""
        if not self.again:
            return
        again, self.again = self.again, []
        _run_again(run, again, self.target)

    def heard(self, record: InputRecord, number: int) -> None:
        """An input the run kept as its input ``number``, which the functions' turns hear
        (``pyct.run.call_turns``)."""
        self.calls.heard(record, number)

    def close(self) -> None:
        """The run ends: no version of its is in use any more."""
        self.calls.in_use.close()

    def _refused(self, state: FunctionState, reason: str) -> None:
        """A refused version, said; its function is not asked about again this run."""
        state.last = SummaryState.FAILED
        self.told.note(VersionRefused(state.name, reason))

    def place(self, site: Site) -> str:
        return f"{self.target.module_of(site.file)}:{site.line}:{site.col}"

    def _unanswered(self, state: FunctionState, answer: Unanswered) -> None:
        """An ask that got no answer, said and kept for its function; one the token limit refused
        left no request, and once the limit is reached no tool asks again."""
        if answer.why is Why.LIMIT:
            self.limit.reach()
            return
        self._sent(state, answer.cost)
        state.last = SummaryState.UNANSWERED
        self.told.note(AskSkipped(SUMMARIES_TOOL, answer.reason))

    def _sent(self, state: FunctionState, cost: AskCost) -> None:
        """The function's state kept once an ask for it was sent, with the connection's try
        number, and no version checked until its answer is; an answer that leaves no token under
        the limit reaches the run's limit."""
        self.functions[state.name] = state
        state.attempts = cost.attempt
        state.checked_on = None
        self.limit.heard(cost)

    def states(self) -> tuple[SiteSummary, ...]:
        """Each function an ask was sent for, at its first site, in code order, as the summary
        line lists it, with what came of its last ask sent."""
        listed = []
        for name, state in self.functions.items():
            site = self.calls.functions.sites[name][0]
            listed.append(
                SiteSummary(
                    name,
                    site.file,
                    site.line,
                    site.col,
                    (ANSWER,),
                    state.version,
                    state.last,
                    state.attempts,
                    state.checked_on,
                )
            )
        return tuple(sorted(listed, key=lambda each: (each.file, each.line, each.col)))


def _run_again(run: Running, numbers: list[int], target: Target) -> None:
    """Run again each input ``numbers`` names, by its number in the run, from 1, once, in run
    order, labeled ``summary``, with no plan, so that each version in use gives the solver its
    forks. Stops once one meets a stop."""
    checks = argument_checks(target)
    for number in sorted(set(numbers)):
        args = run.records[number - 1].args
        if isinstance(run.run_input(Seed.of(args, checks, target.home), Source.SUMMARY), Stop):
            return
