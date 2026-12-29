"""Why each uncovered line was not run: one cause a line, each cause pointing at one party.

A module-level or class-level line the import did not run is the
import's; a line in a function no input entered names the function, even
one the import called. Otherwise the line's function is searched back from
the line, through the code no input ran (``way``): the first side, in test
order, that the search meets of a test that ran and no input took is the
cause, as the sides each input recorded say (``taken``). With none, a raise
into an except block no input ran is the handler's, else the inputs that
ended before the line, else the yield an input was left at
(``README.md › Rules › the summary line``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import logging
import time
import types
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace

from pyct.core.foundation.branch import Branch, Fact, ForkSite, Site
from pyct.results.blocks import owners
from pyct.results.causes import Condition, Reason, Tries, WhyEntry
from pyct.results.coverage import compiled
from pyct.results.endings import Endings, Input
from pyct.results.graphs import OutOfTimeError, Pace, UnaffordableError
from pyct.results.senses import At, against_the_forks, agreements_of, heads_of
from pyct.results.sources import Origins
from pyct.results.taken import Taken
from pyct.results.test_sides import Side
from pyct.results.way import Flow, Fork, Step, Stop

logger = logging.getLogger(__name__)

# what pyct logs for a line no cause explains; a run should never say it
UNEXPLAINED = "no cause explains line %d of %s; it is put down as ended before"


@dataclass(frozen=True)
class Walked:
    """One input as the cause reads it: its forks in order, whether it ended in a failure,
    the lines it covered, its facts, and the sides it took at tests. A decided fact
    (``Fact.decided``) shows the side it took as a fork does."""

    forks: tuple[Branch, ...]
    failed: bool
    lines: frozenset[int] = frozenset()
    facts: tuple[Fact, ...] = ()
    sides: frozenset[Side] = frozenset()

    @property
    def tested(self) -> Iterator[Branch | Fact]:
        """Each condition the input tested, a fork or a decided check, one at a time, so a
        paced walk over them steps each."""
        return itertools.chain(self.forks, (fact for fact in self.facts if fact.decided))


# what the analysis reads the time from; a test sets another
clock = time.monotonic


@dataclass(frozen=True)
class Run:
    """What the run gave the analysis: its inputs, what it tried at each site, and when to stop.

    ``stop_at`` is the monotonic instant past which no more causes are
    worked out, or None for a run with no deadline, which works out every line.
    ``lost`` names the downgrades the inputs recorded at each site that changed
    no argument, in the order first recorded, and ``changed`` the calls that
    changed a tracked list or dict, by site, each by its name with the places
    of the arguments it changed.
    """

    walked: Sequence[Walked]
    tries: Mapping[ForkSite, Tries]
    stop_at: float | None = None
    lost: Mapping[Site, Mapping[str, bool]] = field(default_factory=dict)
    changed: Mapping[Site, Mapping[str, frozenset[int]]] = field(default_factory=dict)

    def late(self, ahead: float = 0.0) -> bool:
        """Whether the stop comes within ``ahead`` seconds, or has come."""
        return self.stop_at is not None and clock() + ahead > self.stop_at


def explain(
    file: str, uncovered: frozenset[int], covered: frozenset[int], run: Run
) -> tuple[WhyEntry, ...]:
    """One entry per cause, for the lines of ``file`` no input ran, the earliest line's first.

    The module's code is read only when a line is left, so a run that
    covered everything reads nothing. The lines left when the run's stop
    comes share one ``not worked out`` entry.
    """
    if not uncovered:
        return ()
    lines = sorted(uncovered)
    by_cause: dict[WhyEntry, list[int]] = {}
    with contextlib.suppress(OutOfTimeError):
        _work_out(file, lines, covered, run, by_cause)
    # a line is placed once its cause is known; whatever the stop left is not worked out
    placed = {line for held in by_cause.values() for line in held}
    left = [line for line in lines if line not in placed]
    if left:
        by_cause[WhyEntry(file, (), Reason.NOT_WORKED_OUT)] = left
    entries = [
        dataclasses.replace(cause, lines=tuple(held)) for cause, held in by_cause.items() if held
    ]
    return tuple(sorted(entries, key=lambda entry: entry.lines[0]))


def _work_out(
    file: str,
    lines: list[int],
    covered: frozenset[int],
    run: Run,
    by_cause: dict[WhyEntry, list[int]],
) -> None:
    """Work out each line's cause into ``by_cause``, until the stop comes.

    The stop comes as ``OutOfTimeError``, raised only where the analysis
    looks at its clock: before each line, at each step of a walk whose work
    grows with the function, the lines or the inputs (``graphs.Pace``), and
    before dis's label pass, which no step can break into.
    """
    # reading every input's forks grows with the inputs, and past the stop no line is worked out
    if run.late():
        raise OutOfTimeError
    seen = _Seen.of(file, covered, run)
    for line in lines:
        if run.late():
            raise OutOfTimeError
        cause = seen.cause(line)
        if cause is not None:
            by_cause.setdefault(cause, []).append(line)


@dataclass
class _Seen:
    """What the run showed about one file: its lines, its inputs' forks, and its code."""

    file: str
    covered: frozenset[int]
    inputs: tuple[Input, ...]
    run: Run
    owners: dict[int, types.CodeType | None]
    # the operator of each fork recorded at each site, raising forks aside (`senses.heads_of`)
    heads: dict[At, frozenset[str]]
    # whether each fork an `is` test recorded of its own agreed with it (`senses.agreements_of`)
    own: dict[At, frozenset[bool]]
    # keyed by the code's id: a large function's code is slow to hash, and `owners` keeps each
    # one alive for as long as this is
    flows: dict[int, _Walk] = field(default_factory=dict)
    # the ids of the functions too large to read before the stop
    left: set[int] = field(default_factory=set)

    @classmethod
    def of(cls, file: str, covered: frozenset[int], run: Run) -> _Seen:
        # inputs that took one path are one input to every question asked of them; one step
        # for each input and each of its forks, since one input may hold many
        pace = Pace(run.late)
        inputs = tuple(
            dict.fromkeys(
                Input(
                    each.lines,
                    tuple(
                        _fork(branch)
                        for branch in pace.each(each.tested)
                        if branch.site.file == file
                    ),
                    each.failed,
                    each.sides,
                )
                for each in pace.each(run.walked)
            )
        )
        heads = heads_of(
            ((branch.site.line, branch.site.col), branch.expression)
            for each in pace.each(run.walked)
            for branch in pace.each(each.tested)
            if branch.site.file == file and not branch.raising
        )
        return cls(file, covered, inputs, run, _owners(file), heads, _own(file, run, pace))

    @functools.cached_property
    def origins(self) -> Origins:
        """Where the values the file's conditions read came from, read when first asked."""
        lost = {
            (site.line, site.col): names
            for site, names in self.run.lost.items()
            if site.file == self.file
        }
        changed = {
            (site.line, site.col): calls
            for site, calls in self.run.changed.items()
            if site.file == self.file
        }
        return Origins(self.file, lost, Pace(self.run.late).step, changed)

    @functools.cached_property
    def _called(self) -> frozenset[int]:
        """The ids of the functions a covered line of which ran."""
        return frozenset(id(self.owners.get(line)) for line in self.covered)

    def cause(self, line: int) -> WhyEntry | None:
        """The one cause of an uncovered line. A line no function holds is the import's.

        None for a line of a function too large to read before the stop: it
        stays unplaced, so it is not worked out, and the next line goes on.
        """
        code = self.owners.get(line)
        if code is None:
            return WhyEntry(file=self.file, lines=(), reason=Reason.IMPORT)
        if id(code) not in self._called:
            return WhyEntry(self.file, (), Reason.NOT_CALLED, function=code.co_qualname)
        if id(code) in self.left:
            return None
        if id(code) not in self.flows:
            try:
                self.flows[id(code)] = _Walk.of(self, code)
            except UnaffordableError:
                self.left.add(id(code))
                return None
        return self.flows[id(code)].cause_of(line)


def _own(file: str, run: Run, pace: Pace) -> dict[At, frozenset[bool]]:
    """Whether each fork an `is` test recorded of its own in ``file`` agreed with it, by site:
    the forks its note marks, never a decided check."""
    return agreements_of(
        ((branch.site.line, branch.site.col), branch.taken, branch.is_held)
        for each in pace.each(run.walked)
        for branch in pace.each(each.forks)
        if branch.is_held is not None and branch.site.file == file and not branch.raising
    )


def _fork(branch: Branch | Fact) -> Fork:
    return (branch.site.line, branch.site.col, branch.taken, branch.raising)


@dataclass
class _Walk:
    """One function's flow, and what a search back from each node no input ran stops at."""

    seen: _Seen
    code: types.CodeType
    flow: Flow
    stops: dict[int, Stop]
    forked: frozenset[tuple[int, int, bool]]
    endings: Endings
    causes: dict[tuple[int, ...], WhyEntry] = field(default_factory=dict)

    @classmethod
    def of(cls, seen: _Seen, code: types.CodeType) -> _Walk:
        each = Pace(seen.run.late).each
        forks = [fork for one in each(seen.inputs) for fork in one.forks]
        raising = frozenset((line, col) for line, col, _, is_raising in each(forks) if is_raising)
        flow = Flow(code, raising, late=seen.run.late)
        sides = frozenset(side for one in each(seen.inputs) for side in one.sides)
        taken = Taken(flow, sides, forks)
        # each `in` and `is` test's sides read as the forks recorded there, before any is marked
        inputs = [(taken.nodes(one.sides), one.forks) for one in each(seen.inputs)]
        flow.swap(against_the_forks(flow, seen.heads, inputs, seen.own))
        passed = flow.marked(seen.covered, taken.proving(forks), taken.nodes(sides))
        stops = flow.stops(flow.ran(seen.covered, passed), taken.untaken)
        forked = frozenset((line, col, is_raising) for line, col, _, is_raising in each(forks))
        proved = tuple(replace(one, forks=taken.proving(one.forks)) for one in each(seen.inputs))
        endings = Endings(flow, proved, passed, taken.nodes, seen.run.late)
        return cls(seen, code, flow, stops, forked, endings)

    def cause_of(self, line: int) -> WhyEntry:
        """The line's cause, found once for every line along one straight run."""
        run = self.flow.run_of(line)
        if run not in self.causes:
            self.causes[run] = self.cause(line)
        return self.causes[run]

    def cause(self, line: int) -> WhyEntry:
        """The side the search back from the line meets first, in test order, else the handler
        of an except block no raise reached, else the inputs that ended before the line, else
        the yield an input was left at, else a handler on another way to the line.

        With none of these, a run that stopped on the way, such as at a raise its caller
        caught, ended before the line. With none of that either the run shows nothing that kept
        the line from running, and it is put down as ended before, which the log says.
        """
        stop = self.flow.stop_of(line, self.stops)
        if stop.side is not None:
            return self._named(self.flow.step(stop.side))
        if stop.raised and self.flow.only_in_handlers(line):
            return self._entry(Reason.HANDLER)
        if self.endings.any_ended(line):
            return self._entry(Reason.ENDED_BEFORE)
        at_yield = self.endings.left_at_yield(line)
        if at_yield is not None:
            return WhyEntry(self.seen.file, (), Reason.SUSPENDED, at_yield=at_yield)
        if stop.raised:
            return self._entry(Reason.HANDLER)
        if not stop.cut:
            logger.warning(UNEXPLAINED, line, self.seen.file)
        return self._entry(Reason.ENDED_BEFORE)

    def _forks_at(self, step: Step) -> bool:
        return (step.line, step.col, step.raising) in self.forked

    def _named(self, step: Step) -> WhyEntry:
        """A condition no input took the side of: not taken when it forked there, else no fork."""
        site = Site(file=self.seen.file, line=step.line, col=step.col)
        condition = Condition(site=site, side=step.side)
        if not self._forks_at(step):
            sources = self.seen.origins.of(self.code, step.line, step.col)
            return WhyEntry(
                self.seen.file, (), Reason.NO_FORK, condition=condition, sources=sources
            )
        tries = self.seen.run.tries.get(ForkSite(site, step.raising), Tries())
        return WhyEntry(self.seen.file, (), Reason.NOT_TAKEN, condition=condition, tries=tries)

    def _entry(self, reason: Reason) -> WhyEntry:
        return WhyEntry(self.seen.file, (), reason)


def _owners(file: str) -> dict[int, types.CodeType | None]:
    """Each line's code, from the module as it reads now.

    A module that no longer reads, such as one deleted during the run,
    places no line in a function, so each of its lines is the import's: no
    call is known to hold it.
    """
    try:
        return owners(compiled(file))
    except (OSError, SyntaxError, ValueError):
        return {}
