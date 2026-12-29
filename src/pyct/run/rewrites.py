"""The condition tool in a run, which ``--llm summaries`` switches on: the stuck moment's rewrites
slot, and the loop's asker, which keeps the first plan whose ask ran out or was unsat at each
condition, and puts a kept rewrite first in each later ask that holds its condition. A plan whose
path already holds its aimed fork's check on the other side is answered ``unsat`` before any ask,
so it is never kept. A request is about a condition's kept plan, and the solver is asked for each
rewrite alone (``pyct.rewrite.tries``).

At a moment, rewrites take each ``not taken`` entry whose tries hold a
``timeout``, an ``unknown`` or an ``unsat``, and each ``no fork`` entry
whose value was not lost at a call a rewrite of its function can answer for
(``WhyEntry.rewritable_losses``), in line order, one condition at a time,
and ask about each up to 4 times (``pyct.rewrite.tries``). A rewrite kept
though it holds for one input only counts as having taken the side, whatever
the ask after it came to, and the condition is said to have ended on a fixed
input. The conditions that end with a kept rewrite are counted, a fixed one apart
from a symbolic one (``Rewrites.kept_answers``). A reply of
``impossible`` ends the asks about that condition and side for the rest of the
run: each later moment gets ``impossible`` back for it, unasked and unsaid.
The solver still tries its fork, since the model can be wrong. When all 4
tries about a condition and side failed, a later moment asks about it again
only once its first request differs from the one those tries began with, such
as when the solver has since given up on a condition that recorded no fork.
While the two are equal it is skipped, unasked and unsaid. Tries that ended
early, such as on an ask that got no answer, do not count as all failed, so
the same request is asked again. A ``no fork``
entry is asked about from the first input in run order that ran its
condition's line, its path that input's forks; with no such input it is
given up, said, unasked. An ask that got no answer is said and ends that
condition's tries; once any tool's reply leaves no token under the limit, or
an ask meets it, no rewrite is asked for again
this run (``pyct.run.token_limit``), and the connection has said so. A
rewrite runs only in a child forked from pyct's process: while pyct's process
runs another thread, before an ask or when the rewrite would run, the
condition is skipped at this moment
(decision llm-model-written-code-runs-only-in-a-forked-child-or-not-at-all).
A condition with no parameter a rewrite may read is given up at this
moment, unasked, so a later tool may take it. A parameter each input builds
as an object, from a seed's form, under a class hint or as a method's
``self``, or an instance a ``run()`` caller hands in, is one a rewrite reads
only as ``name.field`` (``pyct.rewrite.kinds``). The rewrite's child builds
the objects it reads fields of as each input does, with the target's home
module, hints and the build of ``self``, so their constructors run there once
more, and reads each field through pyct's reader, which reads only what the
instance stores (``pyct.binding.stored``); the reader's refusal fails the try
with its reason. A rewrite's run, as each solver ask, gets the solver
timeout, or less when the budget has less.

A reply of the number form (``pyct.rewrite.number``) gets a second child for each number the
solver answers, which runs its build (``_Child.build``).

The rewrite's input, and each input a kept rewrite's ask gives, says
``"source": "summary"``. A kept rewrite whose input takes the other side is
dropped, and said.
"""

from __future__ import annotations

import dataclasses
import time
import types
from collections.abc import Mapping

from pyct.binding.bind import Seed
from pyct.binding.stored import FieldUnreadError, read_field
from pyct.branches.plan import Plan
from pyct.config.llm import SUMMARIES_TOOL
from pyct.core.foundation.branch import Branch, Fact
from pyct.execution.execute import ExecutionResult
from pyct.results.causes import Condition, Reason, WhyEntry
from pyct.results.llm_asks import KeptAnswers, Why
from pyct.results.record import Aim, InputRecord, SolverTally, Source, Stop
from pyct.rewrite.ask import GivenUp, Unread, holds_its_own_check
from pyct.rewrite.condition import FUNCTION, READER
from pyct.rewrite.kept import Kept
from pyct.rewrite.notes import RewriteDropped, RewriteFixed, RewriteGivenUp, RewriteNote
from pyct.rewrite.number import BUILD
from pyct.rewrite.number_try import BuildRun
from pyct.rewrite.provider import RewriteProvider, RewriteRequest
from pyct.rewrite.request import About
from pyct.rewrite.tries import Asking, Tried
from pyct.run.code_context import code_around, function_around
from pyct.run.loop import Asker, Solved, solver_answer
from pyct.run.model_runs import (
    CANNOT_FORK,
    Building,
    CannotFork,
    ModelCall,
    ModelRun,
    can_fork,
    run_model,
)
from pyct.run.notes import AskSkipped
from pyct.run.process import InputStartError
from pyct.run.records import miss_why, solver_tally
from pyct.run.stuck import Handled, Kind, Moment, Outcome, Running, going
from pyct.run.target import Target, argument_checks, execution_context
from pyct.run.tell import Ask, Told
from pyct.run.token_limit import TokenLimit
from pyct.solver.answer import Answer, Sat, Timeout, Unknown, Unsat
from pyct.solver.given import Given

# why a no-fork entry is given up when no input ran its condition's line
NO_INPUT_RAN = "no input ran the condition"


class Rewrites(Asker):
    """The rewrites tool for one run: the picks whose asks gave up, by condition, the rewrites
    kept, the conditions the model called impossible, the first request of the latest tries that
    all failed, by condition, the conditions the last pass's kept rewrites stood in for, the
    solves the tries made, and the kept answers its moments ended with."""

    kind = Kind.REWRITES

    def __init__(
        self,
        provider: RewriteProvider,
        target: Target,
        told: Told,
        limit: TokenLimit | None = None,
    ) -> None:
        self.provider = provider
        self.target = target
        self.told = told
        self.limit = TokenLimit() if limit is None else limit
        self.given_up: dict[Condition, GivenUp] = {}
        self.kept = Kept(target.self_name)
        self.impossible: set[Condition] = set()
        self.all_failed: dict[Condition, RewriteRequest] = {}
        self._used: tuple[Condition, ...] = ()
        self._solves: list[tuple[Answer, float]] = []
        self.kept_answers = KeptAnswers()
        context = execution_context(target)
        # how a rewrite's child builds the objects it reads fields of, as each input does
        self.building = Building(context.home, context.checks, context.self_build)

    @property
    def can_ask(self) -> bool:
        """Whether rewrites may still ask this run: false once the run's token limit is
        reached, by any tool's ask."""
        return not self.limit.reached

    def take(self, entries: tuple[WhyEntry, ...], moment: Moment) -> Handled:
        """Ask about each entry's condition in turn, but one ``_to_ask`` gives an outcome
        unasked; ``took``, ``gave up``, ``skipped`` or ``impossible`` each."""
        outcomes: list[Outcome] = []
        asked = False
        for entry in entries:
            asking = self._to_ask(entry, moment.run)
            if isinstance(asking, Outcome):
                outcomes.append(asking)
                continue
            tried = asking.tries(_Around(moment.run, self.told, self.building, self._solves))
            asked = asked or tried.asked
            outcomes.append(self._outcome(asking, tried))
        return Handled(tuple(outcomes), asked)

    def tally(self) -> SolverTally | None:
        """The solves the tries made this run, by answer, or None when they made none. A pass's
        ask, a kept rewrite's included, is never among them."""
        return solver_tally(self._solves)

    def _to_ask(self, entry: WhyEntry, run: Running) -> Asking | Outcome:
        """The tries an entry's condition gets, or its outcome with none: ``impossible`` for one
        called so, at this moment or an earlier one, ``skipped`` once the run or its tokens are
        spent, what ``_given`` says of one with nothing to ask about, and ``skipped`` for one
        whose first request is still the one its tries all failed on."""
        if entry.condition in self.impossible:
            return Outcome.IMPOSSIBLE
        if self.limit.reached or not going(run):
            return Outcome.SKIPPED
        given = self._given(entry, run)
        if isinstance(given, Outcome):
            return given
        asking = self._asking(given)
        failed = self.all_failed.get(given.condition)
        if failed is not None and failed == asking.first_request:
            return Outcome.SKIPPED
        return asking

    def _given(self, entry: WhyEntry, run: Running) -> GivenUp | Outcome:
        """What an entry's tries are about: the plan kept for a ``not taken`` entry's condition,
        ``skipped`` when none is; for a ``no fork`` entry, the first input that ran its
        condition's line, or ``gave up``, said, when none did."""
        condition = entry.condition
        if condition is None:
            return Outcome.SKIPPED
        if entry.reason is not Reason.NO_FORK:
            return self.given_up.get(condition, Outcome.SKIPPED)
        ran = next(
            (
                (at, record)
                for at, record in enumerate(run.records)
                if condition.site.line in record.covered_lines
            ),
            None,
        )
        if ran is None:
            self.told.note(RewriteGivenUp(condition.site, NO_INPUT_RAN))
            return Outcome.GAVE_UP
        at, record = ran
        origin = Seed.of(record.args, argument_checks(self.target), self.target.home)
        return GivenUp(condition, None, origin, None, record.forks, entry.lines, at)

    def solved(self, wanted: Plan, origin: Seed, limit: float) -> Solved:
        """The ask with each kept rewrite the plan holds in its condition's place first, a kept
        number-form rewrite's declared from the input numbered for it (``Kept.reused``); then,
        when it gives no input, the plan's own, each within what is left of ``limit``. When
        the kept rewrite, in its run or its ask, used up ``limit``, the plan's own does not run
        and the pick ends as a ``timeout`` given in the solver's place (``Solved.in_place``),
        its limit run out. The first plan at a condition
        whose ask ended in ``timeout``, ``unknown`` or ``unsat`` is kept. A plan whose path
        already holds its aimed fork's check on the other side, which no input meets, is
        answered ``unsat`` before any ask or kept rewrite runs, so it is never kept."""
        self._used = ()
        if holds_its_own_check(wanted):
            return _unasked(wanted, Unsat())
        started = time.monotonic()
        reused = self.kept.reused(wanted, origin, _Child(started + limit, self.building).run)
        programs: tuple[Given, ...] = ()
        left = _left(started, limit)
        if reused is not None and left > 0:
            starts = reused.origin or origin
            rewritten = solver_answer(wanted, starts, left, reused.asked)
            if isinstance(rewritten.answer, Sat):
                self._used = reused.conditions
                return dataclasses.replace(rewritten, source=Source.SUMMARY, origin=reused.origin)
            programs = rewritten.asked.programs
        rest = _left(started, limit)
        solved = super().solved(wanted, origin, rest) if rest > 0 else _unasked(wanted, Timeout())
        self._keep(wanted, origin, solved)
        asked = dataclasses.replace(solved.asked, programs=(*programs, *solved.asked.programs))
        seconds = time.monotonic() - started
        return Solved(solved.answer, seconds, asked, in_place=solved.in_place)

    def ran(self, record: InputRecord, number: int) -> None:
        """Drop each kept rewrite the input's ask used whose condition it took the other side
        of, and say so."""
        for condition in self.kept.judged(record, self._used):
            self.told.note(RewriteDropped(condition.site, number))
        self._used = ()

    def heard(self, record: InputRecord, number: int) -> None:
        """Each input the run keeps: rewrites judge their kept rewrites by a pass's input, in
        ``ran``."""

    def waiting(self, moment: Moment) -> bool:
        """Rewrites ask at a moment only about the entries they are handed."""
        return False

    def _keep(self, wanted: Plan, origin: Seed, solved: Solved) -> None:
        """Keep the plan when it is the first at its condition whose ask ran out or was
        unsat."""
        answer = solved.answer
        aimed = wanted.prefix[-1]
        if aimed.raising or not isinstance(answer, Timeout | Unknown | Unsat):
            return
        condition = Condition(aimed.site, aimed.taken)
        self.given_up.setdefault(condition, GivenUp(condition, wanted, origin, miss_why(answer)))

    def _asking(self, given: GivenUp) -> Asking:
        site = given.condition.site
        files = {site.file, *(fork.site.file for fork in given.earlier)}
        modules = {file: self.target.module_of(file) for file in files}
        about = About(
            tested=self.target.name,
            place=f"{modules[site.file]}:{site.line}:{site.col}",
            function=function_around(site.file, site.line, site.col),
            code=code_around(site.file, site.line),
            modules=modules,
        )
        target = self.target
        parameters = tuple(given.origin.args)
        return Asking(self.provider, given, about, parameters, self.kept, target.self_class)

    def _outcome(self, asking: Asking, tried: Tried) -> Outcome:
        """What the tries come to, said: an ask that got no answer is skipped, unless a fixed
        rewrite before it stands, once the token limit is reached, by a reply or a refused ask,
        no tool asks again, a condition the model called impossible is kept as such, and the first
        request of tries that all failed is kept for later moments to compare theirs with."""
        condition = asking.given.condition
        if tried.spent:
            self.limit.reach()
        unanswered = tried.unanswered
        if unanswered is not None:
            if unanswered.why is Why.LIMIT:
                self.limit.reach()
            else:
                self.told.note(AskSkipped(SUMMARIES_TOOL, unanswered.reason))
            return self._took(condition, tried) if tried.took else Outcome.SKIPPED
        if tried.impossible:
            self.impossible.add(condition)
            return Outcome.IMPOSSIBLE
        if tried.all_failed:
            self.all_failed[condition] = asking.first_request
        if tried.took:
            return self._took(condition, tried)
        return Outcome.SKIPPED if tried.ended is not None else Outcome.GAVE_UP

    def _took(self, condition: Condition, tried: Tried) -> Outcome:
        """The side taken by the rewrite kept, counted as symbolic or fixed, a fixed one said."""
        symbolic, fixed = self.kept_answers.symbolic, self.kept_answers.fixed
        if tried.fixed:
            self.told.note(RewriteFixed(condition.site))
            self.kept_answers = KeptAnswers(symbolic, fixed + 1)
        else:
            self.kept_answers = KeptAnswers(symbolic + 1, fixed)
        return Outcome.TOOK


class _Around:
    """The run as a condition's tries see it, at one moment, and how a rewrite's child builds
    the objects it reads fields of."""

    def __init__(
        self,
        run: Running,
        told: Told,
        building: Building,
        solves: list[tuple[Answer, float]],
    ) -> None:
        self.run = run
        self.told = told
        self.building = building
        self.solves = solves

    def going(self) -> bool:
        return going(self.run)

    def blocked(self) -> str | None:
        """Why no rewrite can run now: pyct's process runs another thread; None when one can."""
        return None if can_fork() else CANNOT_FORK

    def ask(self, asked: tuple[Branch | Fact, ...], given: GivenUp) -> Answer | None:
        """The solver's answer to ``asked`` alone, from ``given``'s input, within the seconds
        one ask gets, its programs handed out as the run's asks are and its answer and seconds
        kept; None when no time is left."""
        limit = self._limit()
        if limit <= 0:
            return None
        wanted = given.plan or _own_fork_plan(asked, given.path)
        solved = solver_answer(wanted, given.origin, limit, asked)
        self.run.tell_ask(solved.asked)
        self.solves.append((solved.answer, solved.seconds))
        return solved.answer

    def _limit(self) -> float:
        """The solver timeout, or the budget's rest when that is less."""
        bounds = self.run.bounds
        if bounds.until is None:
            return bounds.solver_timeout
        return min(bounds.solver_timeout, bounds.until - time.monotonic())

    def pause(self, seconds: float) -> None:
        self.run.pause(seconds)

    def note(self, note: RewriteNote) -> None:
        self.told.note(note)

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        return _Child(time.monotonic() + self._limit(), self.building).run(code, args)

    def build(self, code: types.CodeType, args: Mapping[str, object]) -> BuildRun | str:
        return _Child(time.monotonic() + self._limit(), self.building).build(code, args)

    def run_input(self, seed: Seed, plan: Plan | None) -> InputRecord | Stop:
        return self.run.run_input(seed, Source.SUMMARY, plan)


class _Child:
    """Runs a rewrite in a child forked from pyct's process, which must end by ``until``, and
    builds the objects it reads fields of as ``building`` says, its fields read by pyct's
    reader."""

    def __init__(self, until: float, building: Building) -> None:
        self.until = until
        self.building = building

    def run(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        """What the rewrite's call recorded, why the reader read no field, or why it did not
        run."""
        call = ModelCall(
            code, FUNCTION, args, {READER: read_field}, self.building, (FieldUnreadError,)
        )
        ran = self._called(call)
        if isinstance(ran, str):
            return ran
        return ran.result if ran.ended is None else Unread(ran.ended)

    def build(self, code: types.CodeType, args: Mapping[str, object]) -> BuildRun | str:
        """What the build's call on the number in ``args`` gave, with the term of each tracked
        value, or why it did not run."""
        ran = self._called(ModelCall(code, BUILD, args, terms=True))
        if isinstance(ran, str):
            return ran
        return BuildRun(ran.answer, ran.terms, ran.result, ran.unencoded)

    def _called(self, call: ModelCall) -> ModelRun | str:
        """The call run in a child, or why no child ran it."""
        try:
            ran = run_model(call, self.until)
        except InputStartError as error:
            return f"cannot start a child: {error}"
        return CANNOT_FORK if isinstance(ran, CannotFork) else ran


def _own_fork_plan(asked: tuple[Branch | Fact, ...], path: int) -> Plan:
    """The plan that names a rewrite's ask, its own fork last, on the input ``path`` names."""
    forks = tuple(item for item in asked if isinstance(item, Branch))
    return Plan(forks, Aim(forks[-1].site, len(forks) - 1), path)


def _unasked(wanted: Plan, answer: Answer) -> Solved:
    """The answer for a plan the solver was not asked about: ``unsat`` for one whose path holds
    its aimed fork's check on the other side, or ``timeout`` for one whose limit a kept rewrite
    used up, in its run or its ask, before the plan's own ask could run."""
    return Solved(answer, 0.0, Ask(0, wanted.aim, wanted.path, ()), in_place=True)


def _left(started: float, limit: float) -> float:
    """What is left of ``limit`` seconds counted from ``started``."""
    return limit - (time.monotonic() - started)
