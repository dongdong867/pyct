"""What one input did, as its record, and the answer a fork's ask ended in when it gave no input."""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import assert_never

from pyct.branches.compare import compare
from pyct.branches.plan import Plan
from pyct.execution.execute import ExecutionResult
from pyct.results.record import (
    InputRecord,
    MissWhy,
    SolverCounts,
    SolverSeconds,
    SolverTally,
    Source,
)
from pyct.solver.answer import Answer, Error, Sat, Timeout, Unknown, Unsat


def miss_why(answer: Unsat | Unknown | Timeout) -> MissWhy:
    """The answer a fork's ask ended in when it gave no input, in the run's own words.

    A match rather than a table, so a new answer fails the type check
    instead of a run.
    """
    match answer:
        case Unsat():
            return MissWhy.UNSAT
        case Unknown():
            return MissWhy.UNKNOWN
        case Timeout():
            return MissWhy.TIMEOUT
        case _:
            assert_never(answer)


def solver_tally(solves: Sequence[tuple[Answer, float]]) -> SolverTally | None:
    """The tally of the solves a rewrite's tries made, each an answer and the seconds it took,
    or None when no solve was made. A solve the solver failed on counts in no bucket."""
    if not solves:
        return None
    counts: defaultdict[str, int] = defaultdict(int)
    seconds: defaultdict[str, float] = defaultdict(float)
    for answer, took in solves:
        bucket = _bucket(answer)
        if bucket is not None:
            counts[bucket] += 1
            seconds[bucket] += took
    return SolverTally(
        SolverCounts(**{name: counts[name] for name in _names(SolverCounts)}),
        SolverSeconds(**{name: seconds[name] for name in _names(SolverSeconds)}),
    )


def _bucket(answer: Answer) -> str | None:
    """The field of ``SolverCounts`` an answer counts in, None for a solve the solver failed on.

    A match rather than a table, so a new answer fails the type check instead of a run.
    """
    match answer:
        case Sat():
            return "sat"
        case Unsat() | Unknown() | Timeout():
            return miss_why(answer).value
        case Error():
            return None
        case _:
            assert_never(answer)


def _names(of: type) -> list[str]:
    return [field.name for field in dataclasses.fields(of)]


def record_of(
    args: Mapping[str, object],
    executed: ExecutionResult,
    wanted: Plan | None = None,
    seconds: float | None = None,
) -> InputRecord:
    """What one input did. A plan makes it the solver's, aimed and read against that plan, and
    ``seconds`` is how long the ask for it took.

    The lines are the tracer's, unmeasured: Coverage.of is where the scope is applied.
    """
    return InputRecord(
        args=args,
        forks=executed.branches,
        facts=executed.facts,
        covered_lines=executed.lines,
        failure=executed.failure,
        downgrades=executed.downgrades,
        source=Source.SEED if wanted is None else Source.SOLVER,
        aim=None if wanted is None else wanted.aim,
        mismatch_at=None if wanted is None else compare(wanted.prefix, executed.branches),
        reach=executed.reach,
        solver_seconds=seconds,
        drops=executed.drops,
        losses=executed.losses,
    )


def source_of(wanted: Plan, source: Source) -> Source:
    """Where the input a pass's answer gave came from: ``rewrite`` for the solver's own answer
    when the fork aimed at is a version's, one a version recorded or one that reads a value a
    version gave (``Branch.summary``), else ``source``, a kept rewrite's included."""
    if source is Source.SOLVER and wanted.prefix[-1].summary:
        return Source.REWRITE
    return source
