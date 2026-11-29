"""One input's record, and the result of one run."""

import contextlib
import dataclasses
import functools
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from pyct.config.goal import Goal
from pyct.core.foundation.branch import (
    Branch,
    Fact,
    ForkSite,
    FormulaDrop,
    LossRun,
    PieceRun,
    Site,
)
from pyct.results.coverage import Coverage, Reach
from pyct.results.failure import Failure
from pyct.results.graphs import LONGEST_STRETCH, OutOfTimeError, Pace
from pyct.results.llm_asks import LoopSummary
from pyct.results.why import Run, Tries, Walked, WhyEntry, explain

# how long past a run's deadline pyct goes on working out why lines were missed
ANALYSIS_GRACE = 0.5


class Source(StrEnum):
    """Where an input came from. The values are the words on the line."""

    SEED = "seed"
    SOLVER = "solver"
    # a seed the LLM suggested, which runs after the user's own seeds
    LLM_SEED = "llm_seed"
    # an input the solver gave for the LLM's rewrite of a condition it gave up on
    REWRITE = "rewrite"
    # an input run again once a loop's formula came into use, or one the solver gave for a
    # formula's fork: one a loop's formula recorded, or one that reads a value a formula gave
    SUMMARY = "summary"
    # an input the LLM guessed at a stuck moment for lines no other tool reached
    GUESS = "guess"


@dataclass(frozen=True)
class Aim:
    """The fork an input was solved for: where it is, and where on the path.

    ``raising`` says the fork is an operation's before a raise (``Branch.raising``).
    """

    site: Site
    position: int
    raising: bool = False


@dataclass(frozen=True)
class DowngradeCount:
    """A run of consecutive calls of one method or dunder, at one site, that dropped the condition.

    ``site`` is where the calls were made, found as a fork's site is.
    """

    name: str
    count: int
    site: Site


@dataclass(frozen=True)
class InputRecord:
    """What one input did: its arguments, the forks it took, the lines it reached.

    ``failure`` is how it ended when it did not return. ``downgrades`` names
    each call that dropped the condition, in order, a run of one method or
    dunder at one site counted as a single entry.

    ``aim`` is the fork the solver was asked for, and ``mismatch_at`` the
    first position where the run left that plan. A seed is aimed at nothing,
    so both stay ``None``. ``facts`` are what its path held beside the forks,
    and ``reach`` the functions it entered and the ways their branches went,
    neither of which a line prints.

    ``solver_seconds`` is how long the ask that gave the input took, from the
    start of writing it to its answer. It is set exactly for an input a pass's
    ask gave, a kept rewrite's included, and None for every other input. It is
    a measurement, which no two runs share, so two records compare without it.
    ``first_covered`` is the lines this input covered that no earlier input
    and not the import did, keyed by file as coverage is. ``pieces`` are the
    recorded runs of the pieces of the target's code, with the interception's
    pieces switch on (`pyct.core.entry.pieces`), which no line prints, and
    ``drops`` each loop's formula dropped in the input (`pyct.core.entry.in_use`),
    which no line prints either, and ``losses`` the recorded runs of its loss sites, with
    summaries switched on (`pyct.core.entry.losses`), which no line prints. ``called`` is the
    lines it ran in each other file of the target's package and ``called_entered`` the lines
    of the functions it entered there, by file, kept only in a run with a tool that takes
    missed lines; ``covered_lines`` stays the target's file alone.
    """

    args: Mapping[str, object]
    forks: tuple[Branch, ...]
    covered_lines: frozenset[int]
    failure: Failure | None = None
    downgrades: tuple[DowngradeCount, ...] = ()
    source: Source = Source.SEED
    aim: Aim | None = None
    mismatch_at: int | None = None
    facts: tuple[Fact, ...] = ()
    reach: Reach = field(default_factory=Reach)
    solver_seconds: float | None = field(default=None, compare=False)
    first_covered: Mapping[str, frozenset[int]] = field(default_factory=dict)
    pieces: tuple[PieceRun, ...] = ()
    drops: tuple[FormulaDrop, ...] = ()
    losses: tuple[LossRun, ...] = ()
    called: Mapping[str, frozenset[int]] = field(default_factory=dict)
    called_entered: Mapping[str, frozenset[int]] = field(default_factory=dict)

    def lines_in(self, file: str, *, in_callee: bool) -> frozenset[int]:
        """The lines it ran in ``file``: its ``covered_lines`` in the target's file, and what
        ``called`` keeps when ``in_callee`` says ``file`` is another file of its package."""
        return self.called.get(file, frozenset()) if in_callee else self.covered_lines


class StopKind(StrEnum):
    """Why a run ended. ``Stop.reason`` turns a kind into the words on the
    ``stopped`` line, adding the N a plateau stop names."""

    # the pool has no open fork left: every fork of every path was aimed at, or
    # both its sides ran
    NO_FORK = "no fork to flip"
    BUDGET = "budget spent"
    # every line of the functions the inputs entered is covered, and each branch of them an
    # input reached went each of its ways
    FULL = "every line and branch covered"
    NO_GAIN = "no gain"
    SOLVER_FAILED = "solver failed"
    # pyct could not start a process for an input; the detail is the system's reason
    COULD_NOT_START = "could not start an input"


@dataclass(frozen=True)
class Stop:
    """How the run ended: what went wrong when something did, and the plateau it ran out of.

    ``reason`` is the words both the stderr line and the summary line carry,
    which is the kind's own for every stop but a no-gain one.
    """

    kind: StopKind
    detail: str | None = None
    plateau: int | None = None

    def __post_init__(self) -> None:
        if self.kind is StopKind.NO_GAIN and self.plateau is None:
            raise ValueError("a no-gain stop names its plateau")

    @property
    def reason(self) -> str:
        """Why the run ended, in the words the ``stopped`` line carries.

        One source for the summary line and the stderr line, so the two
        streams cannot drift apart.
        """
        if self.kind is StopKind.NO_GAIN:
            return f"{self.kind.value} in {self.plateau} inputs"
        return self.kind.value


class MissWhy(StrEnum):
    """The answer a fork's ask ended in when it gave no input, which the run's asker may give
    in the solver's place. The words on the line."""

    UNSAT = "unsat"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class Miss:
    """A fork the run asked for and got no input to: where it is, and the answer its ask ended
    in, from the solver or from the run's asker in the solver's place.

    ``raising`` says the fork is an operation's before a raise (``Branch.raising``).
    ``solver_seconds`` is how long the ask took, from the start of writing it to its answer,
    a measurement two misses compare without; for an answer the asker gave in the solver's
    place, the seconds ``SolverSeconds`` says it adds.
    """

    site: Site
    why: MissWhy
    raising: bool = False
    solver_seconds: float = field(default=0.0, compare=False)


@dataclass(frozen=True)
class Environment:
    """What the run ran in, gathered once per run, in the run layer.

    ``cvc5`` is the version ``cvc5 --version`` reports, or ``None`` when the
    probe failed. A failed probe never stops the run. ``isolated`` says each
    input ran in a process of its own, rather than in pyct's, so a tool
    comparing two runs knows which kind each was.
    """

    python: str
    cvc5: str | None
    platform: str
    isolated: bool


@dataclass(frozen=True)
class SolverCounts:
    """How many of the passes' asks ended in each answer. An answer the run's asker gave in
    the solver's place counts under that answer."""

    sat: int
    unsat: int
    unknown: int
    timeout: int


@dataclass(frozen=True)
class SolverSeconds:
    """How many seconds the passes' asks took, summed by the answer each ended in. An answer
    the run's asker gave in the solver's place adds 0.0 for an ``unsat`` given before any ask,
    and, for a ``timeout`` given once a kept rewrite's run and ask used up the pick's limit, the
    seconds those took."""

    sat: float
    unsat: float
    unknown: float
    timeout: float


@dataclass(frozen=True)
class RunResult:
    """One run of one function: its records, the coverage they add up to, and how it ended.

    ``misses`` are the forks the passes' asks gave no input for. A miss is never
    why the run stopped; ``stopped`` carries the loop's own reason.
    ``untried`` counts the forks the run never tried at each site: still open
    when it stopped, or picked and then left by the stop.
    ``deadline`` is the monotonic instant the run's budget ends, None with no budget.
    ``goal`` is what the run was for.
    ``summaries`` is each loop the summaries tool sent an ask for, in code order.
    """

    entry: str
    records: tuple[InputRecord, ...]
    coverage: Coverage
    stopped: Stop
    environment: Environment
    misses: tuple[Miss, ...] = ()
    untried: Mapping[ForkSite, int] = field(default_factory=dict)
    deadline: float | None = None
    goal: Goal = Goal.COVERAGE
    summaries: tuple[LoopSummary, ...] = ()

    @property
    def inputs(self) -> int:
        """How many inputs ran, which is how many lines came before the summary."""
        return len(self.records)

    @property
    def solver(self) -> SolverCounts:
        """The answers the passes' asks ended in, derived so the counts can never disagree
        with the misses. An answer the run's asker gave in the solver's place counts under
        that answer.

        An input a pass's sat ask gave is its one ``sat``, whether the solver
        or a kept rewrite's ask gave it. Every other answer of a pass's ask gave
        no input and is already a miss. The asks a rewrite's try makes between
        passes are not counted, and neither is the input such a try runs.
        """
        whys = [miss.why for miss in self.misses]
        return SolverCounts(
            sat=sum(1 for record in self.records if _from_a_pass(record)),
            unsat=whys.count(MissWhy.UNSAT),
            unknown=whys.count(MissWhy.UNKNOWN),
            timeout=whys.count(MissWhy.TIMEOUT),
        )

    @property
    def solver_seconds(self) -> SolverSeconds:
        """The seconds of the passes' asks, summed by the answer each ended in: the ask of an
        input a pass's ask gave was sat, and every other pass's ask is a miss. The asks a
        rewrite's try makes between passes are not counted."""
        given = [record.solver_seconds for record in self.records]
        by_why = {why: 0.0 for why in MissWhy}
        for miss in self.misses:
            by_why[miss.why] += miss.solver_seconds
        return SolverSeconds(
            sat=sum(seconds for seconds in given if seconds is not None),
            unsat=by_why[MissWhy.UNSAT],
            unknown=by_why[MissWhy.UNKNOWN],
            timeout=by_why[MissWhy.TIMEOUT],
        )

    @functools.cached_property
    def why_uncovered(self) -> tuple[WhyEntry, ...]:
        """Why each uncovered line was not run, one entry per cause, file by file.

        The lines are the run's uncovered ones, which the import did not run
        either, and each cause is read off what the inputs alone ran. Worked
        out the first time it is read, from the module's code and the run's
        inputs, so a caller that never reads it never pays for it. A run with
        a deadline works causes out until at most half a second past it, so
        it still ends within one second of it; the lines left then are not
        worked out.
        """
        # the analysis sees its stop at most one stretch late, so it stops that much early
        grace = ANALYSIS_GRACE - LONGEST_STRETCH
        stop_at = None if self.deadline is None else self.deadline + grace
        return why_uncovered(self.records, self.misses, self.untried, self.coverage, stop_at)


def why_uncovered(
    records: Sequence[InputRecord],
    misses: Sequence[Miss],
    untried: Mapping[ForkSite, int],
    coverage: Coverage,
    stop_at: float | None,
) -> tuple[WhyEntry, ...]:
    """Why each line ``coverage`` leaves uncovered was not run, one entry per cause, file by
    file, from the inputs that ran, the misses and the forks never tried, at a run's end or
    part way through it.

    ``stop_at`` is the monotonic instant past which no cause is worked out,
    or None to work out every line; the lines left then share one ``not
    worked out`` entry. The analysis may see the stop up to
    ``LONGEST_STRETCH`` late.

    A file of ``coverage`` that an input entered a function of as another
    file of the target's package (``called_files``) is read off the lines
    the inputs ran there, and any other file off their ``covered_lines``.
    """
    run = Run((), {}, stop_at=stop_at)
    # the tries are read only when a cause can still be worked out; tries the stop cut short
    # leave every line not worked out
    if not run.late():
        with contextlib.suppress(OutOfTimeError):
            pace = Pace(run.late)
            tries = _tries(records, misses, untried, pace)
            run = Run((), tries, stop_at=stop_at, lost=_lost(records, pace))
    called = called_files(records)
    entries: list[WhyEntry] = []
    for file, lines in coverage.uncovered.items():
        walked = walked_in(records, file, file in called)
        # what the inputs ran, without the import's lines: a function only the import called
        # is one no input entered, and its lines the import skipped are not called
        ran = frozenset[int]().union(*(each.lines for each in walked))
        held = dataclasses.replace(run, walked=walked)
        entries += explain(file, lines, ran & coverage.lines[file], held)
    return tuple(entries)


def called_files(records: Sequence[InputRecord]) -> frozenset[str]:
    """The other files of the target's package the inputs entered a function of."""
    return frozenset(file for record in records for file in record.called_entered)


def walked_in(records: Sequence[InputRecord], file: str, in_callee: bool) -> list[Walked]:
    """Each input as the causes read it in ``file``, its lines there as ``lines_in`` reads
    them when ``in_callee`` says ``file`` is another file of its package, one that holds a
    function the target calls."""
    return [
        Walked(
            record.forks,
            record.failure is not None,
            record.lines_in(file, in_callee=in_callee),
            record.facts,
        )
        for record in records
    ]


def _from_a_pass(record: InputRecord) -> bool:
    """Whether a pass's sat ask gave the input: the solver's, a kept rewrite's, which carries
    its ask's seconds as a try's input does not, or one for a fork a formula gave, which carries
    them as an input run again does not."""
    if record.source in (Source.REWRITE, Source.SUMMARY):
        return record.solver_seconds is not None
    return record.source is Source.SOLVER


def _lost(records: Sequence[InputRecord], pace: Pace) -> dict[Site, tuple[str, ...]]:
    """The names of the downgrades the inputs recorded at each site, in the order first
    recorded, each a step of ``pace``."""
    names: dict[Site, dict[str, None]] = {}
    for record in records:
        for entry in pace.each(record.downgrades):
            names.setdefault(entry.site, {})[entry.name] = None
    return {site: tuple(held) for site, held in names.items()}


def _tries(
    records: Sequence[InputRecord],
    misses: Sequence[Miss],
    untried: Mapping[ForkSite, int],
    pace: Pace,
) -> dict[ForkSite, Tries]:
    """What happened at each site each time the run could have flipped a fork there.

    An input may hold many facts, so each is a step of ``pace``, which raises OutOfTimeError
    when the analysis's stop comes."""
    counts: dict[ForkSite, Counter[str]] = {}
    for where, count in untried.items():
        counts.setdefault(where, Counter())["not_tried"] += count
    for miss in misses:
        counts.setdefault(ForkSite(miss.site, miss.raising), Counter())[miss.why.value] += 1
    for record in records:
        if record.aim is not None and record.mismatch_at is not None:
            aimed = ForkSite(record.aim.site, record.aim.raising)
            counts.setdefault(aimed, Counter())["left_the_plan"] += 1
        # one an input, however often it decided the check there
        for where in {fact.where for fact in pace.each(record.facts) if fact.decided}:
            counts.setdefault(where, Counter())["decided"] += 1
    fields = [field.name for field in dataclasses.fields(Tries)]
    return {site: Tries(*(counted[name] for name in fields)) for site, counted in counts.items()}
