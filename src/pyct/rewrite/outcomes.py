"""How a rewrite's try fails, or ends the condition's tries."""

from __future__ import annotations

from dataclasses import dataclass

# why the tries end when the run can no longer go on
BUDGET_SPENT = "budget spent"


@dataclass(frozen=True)
class TryFailed:
    """A try that fails, and why; ``solver_gave_up`` says the solver's ``timeout`` or
    ``unknown`` ended it."""

    reason: str
    solver_gave_up: bool = False


@dataclass(frozen=True)
class TryEnded:
    """A try that ends the condition's tries at this moment, and why."""

    reason: str
