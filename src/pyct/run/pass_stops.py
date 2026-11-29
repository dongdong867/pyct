"""The stops a pass of the run's loop checks: the budget, full coverage and the plateau."""

from __future__ import annotations

import time

from pyct.config.goal import Goal
from pyct.results.coverage import Progress, no_gain
from pyct.results.record import Stop, StopKind
from pyct.run.bounds import Bounds


def _spent_or_covered(bounds: Bounds, progress: Progress) -> Stop | None:
    """The stop on a spent budget, then on every line and branch covered, for the coverage
    goal, as ``_attempt`` checks them. None when neither holds."""
    stop = _budget_stop(bounds)
    if stop is None and bounds.goal is Goal.COVERAGE and progress.full():
        return Stop(StopKind.FULL)
    return stop


def _budget_stop(bounds: Bounds) -> Stop | None:
    """The stop on a spent budget, None while some is left."""
    return Stop(StopKind.BUDGET) if _spent(_seconds_left(bounds.until)) else None


def _covered_or_plateau(bounds: Bounds, progress: Progress) -> Stop | None:
    """The stop on every line and branch covered, for the coverage goal, then the plateau, which
    counts only the inputs after the last seed and so never holds while one waits. None when
    neither holds."""
    if bounds.goal is Goal.COVERAGE and progress.full():
        return Stop(StopKind.FULL)
    plateau = bounds.plateau
    after_the_seeds = len(progress.covered) - bounds.seeds
    if plateau is not None and after_the_seeds >= plateau and no_gain(progress.covered, plateau):
        return Stop(StopKind.NO_GAIN, plateau=plateau)
    return None


def _seconds_left(until: float | None) -> float | None:
    """The seconds the deadline still allows. No deadline, no limit."""
    return None if until is None else until - time.monotonic()


def _spent(left: float | None) -> bool:
    """Whether the budget is spent. A deadline that has passed is no time at all; cvc5 reads
    ``--tlimit-per=0`` as no limit."""
    return left is not None and left <= 0


def _solve_limit(bounds: Bounds, left: float | None) -> float:
    """The seconds one solve gets: the solver timeout, or ``left`` when the budget has less.

    ``left`` is read once, before the budget check, so a solve always gets
    the same time the check found above zero.
    """
    return bounds.solver_timeout if left is None else min(bounds.solver_timeout, left)
