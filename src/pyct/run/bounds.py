"""When a run must stop: its deadline, plateau, solve limit and goal, as one value."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

from pyct.config.budget import Budget
from pyct.config.goal import Goal
from pyct.config.limits import Limits
from pyct.config.solver_timeout import DEFAULT_SECONDS
from pyct.results.coverage import Progress, no_gain
from pyct.results.record import Stop, StopKind


@dataclass(frozen=True)
class Bounds:
    """When the loop must stop asking, and how long one solve may take.

    The budget becomes an instant here, because the clock starts when the call
    does, not when the person typed the seconds. The solver timeout stays
    seconds, because each solve starts its own clock. ``goal`` says whether
    the loop stops once every line and branch is covered, and ``seeds`` how
    many inputs the plateau leaves out before it counts. ``budget`` keeps
    the budget's seconds, which a stuck moment's stretch is a share of
    (``pyct.run.stuck``). All in one value, so the loop and each pass keep
    to five parameters.
    """

    until: float | None = None
    plateau: int | None = None
    solver_timeout: float = DEFAULT_SECONDS
    goal: Goal = Goal.COVERAGE
    seeds: int = 1
    budget: float | None = None

    @classmethod
    def of(cls, limits: Limits, seeds: int) -> Bounds:
        return cls(
            until=deadline_for(limits.budget),
            plateau=limits.plateau.inputs,
            solver_timeout=limits.solver_timeout.seconds,
            goal=limits.goal,
            seeds=seeds,
            budget=limits.budget.seconds,
        )

    def paused(self, seconds: float) -> Bounds:
        """The bounds with the deadline ``seconds`` later: the clock paused for a wait that is
        not the run's own work, such as the LLM's answer. No deadline stays none."""
        until = None if self.until is None else self.until + seconds
        return dataclasses.replace(self, until=until)


def deadline_for(budget: Budget) -> float | None:
    """The monotonic instant the call must end by. No seconds, no deadline."""
    return None if budget.seconds is None else time.monotonic() + budget.seconds


def seconds_left(until: float | None) -> float | None:
    """The seconds the deadline still allows. No deadline, no limit."""
    return None if until is None else until - time.monotonic()


def spent(left: float | None) -> bool:
    """Whether the budget is spent. A deadline that has passed is no time at all; cvc5 reads
    ``--tlimit-per=0`` as no limit."""
    return left is not None and left <= 0


def solve_limit(bounds: Bounds, left: float | None) -> float:
    """The seconds one solve gets: the solver timeout, or ``left`` when the budget has less.

    ``left`` is read once, before the budget check, so a solve always gets
    the same time the check found above zero.
    """
    return bounds.solver_timeout if left is None else min(bounds.solver_timeout, left)


def spent_or_covered(bounds: Bounds, progress: Progress) -> Stop | None:
    """The stop on a spent budget, then on every line and branch covered, for the coverage
    goal, as ``_attempt`` checks them. None when neither holds."""
    if spent(seconds_left(bounds.until)):
        return Stop(StopKind.BUDGET)
    if bounds.goal is Goal.COVERAGE and progress.full():
        return Stop(StopKind.FULL)
    return None


def covered_or_plateau(bounds: Bounds, progress: Progress) -> Stop | None:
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
