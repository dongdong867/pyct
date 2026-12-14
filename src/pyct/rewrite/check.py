"""The check before a rewrite of a condition with a fork is kept: up to ``EXTRA`` more inputs the
solver gives for the rewrite's own ask, each run on the real code. It asks no model.

Each further ask holds what the rewrite's first ask held, and one fork for
each input found before, taken false, that says the values the rewrite's own
forks read are not all as that input had them. A value is one of the input's
leaves, read as ``pyct.binding.bind.access_name`` reads an access, and is
written as core writes a plain operand; a value core cannot write as one,
such as a str holding a character cvc5 does not, is left out of that fork.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from pyct.binding.bind import Seed, access_name
from pyct.binding.model import apply
from pyct.branches.plan import Plan
from pyct.core.foundation.branch import Branch, Expression, Fact
from pyct.core.numbers.numbers import operand
from pyct.core.strs.str_operands import literal
from pyct.core.strs.strs import ConcolicStr
from pyct.results.record import InputRecord, Stop
from pyct.rewrite.ask import GivenUp, Recorded, reached
from pyct.solver.answer import Answer, Error, Sat, Timeout, Unknown, Unsat

# the inputs the check asks the solver for beyond the rewrite's first
EXTRA = 3


class Solving(Protocol):
    """The run as a rewrite's solver asks see it: whether to go on, the solver's answer to a
    rewrite's ask, and a real input run, aimed at a plan when one is given."""

    def going(self) -> bool: ...

    def ask(self, asked: tuple[Branch | Fact, ...], given: GivenUp) -> Answer | None:
        """The solver's answer to ``asked`` alone, from ``given``'s input, within the seconds
        one ask gets; None when no time is left."""
        ...

    def run_input(self, seed: Seed, plan: Plan | None) -> InputRecord | Stop: ...


@dataclass(frozen=True)
class Ran:
    """An input the solver gave for a rewrite's ask, and its run on the real code."""

    seed: Seed
    record: InputRecord


@dataclass(frozen=True)
class Checked:
    """A check that kept its rewrite: how many inputs took the wanted side, its first one
    included, and whether the solver found no further input the rewrite holds for."""

    inputs: int
    no_further: bool


# what one of a rewrite's solver asks ended with, when it gave no input that ran
type Unsolved = Stop | Unsat | Unknown | Timeout | Error | None


def solved(asked: tuple[Branch | Fact, ...], given: GivenUp, around: Solving) -> Ran | Unsolved:
    """The input the solver gives for ``asked`` alone, from ``given``'s input, and its run on
    the real code aimed at ``given``'s plan; else the stop that run met, the solver's answer
    when it gave no input, or None when no time was left for the ask."""
    answer = around.ask(asked, given)
    if not isinstance(answer, Sat):
        return answer
    seed = apply(given.origin, answer.model)
    record = around.run_input(seed, given.plan)
    return record if isinstance(record, Stop) else Ran(seed, record)


def check(items: Recorded, first: Ran, given: GivenUp, around: Solving) -> Checked | Ran | Unsolved:
    """The check of a rewrite whose ask holds ``items`` and whose first input ``first`` took
    the wanted side: ``Checked`` when each further input took it too, or the solver answered
    ``unsat`` for another; else the further input that took the other side, or how a further
    ask ended without one, None for a budget spent before it."""
    ruled_out: list[Branch] = []
    found = first
    for count in range(1, EXTRA + 1):
        fork = _ruled_out(items.items, found.seed)
        ruled_out.extend(() if fork is None else (fork,))
        if not around.going():
            return None
        ran = solved((*items.items, *ruled_out), given, around)
        if isinstance(ran, Unsat):
            return Checked(count, True)
        if not isinstance(ran, Ran) or not reached(ran.record, given):
            return ran
        found = ran
    return Checked(EXTRA + 1, False)


def _ruled_out(items: tuple[Branch | Fact, ...], seed: Seed) -> Branch | None:
    """The fork, taken false, whose expression says each value the rewrite's own forks read is
    as it was on ``seed``, at the site of the rewrite's own branch; None when it reads none
    that ``seed`` holds as a leaf and core can write."""
    forks = [item for item in items if isinstance(item, Branch)]
    equal: Expression = None
    for part, value in _values(forks, seed.values):
        each: Expression = ["==", part, value]
        equal = each if equal is None else ["&", equal, each]
    return None if equal is None else Branch(equal, False, forks[-1].site)


def _values(
    forks: list[Branch], values: Mapping[str, object]
) -> list[tuple[Expression, Expression]]:
    """Each value the forks read that ``values`` holds as a leaf, once, in the order the forks
    read them: the access the forks read it with, and its value written as core writes a
    plain operand."""
    known: dict[int, str | None] = {}
    found: dict[str, tuple[Expression, Expression]] = {}
    pending: list[Expression] = [fork.expression for fork in reversed(forks)]
    while pending:
        part = pending.pop()
        name = access_name(part, known) if isinstance(part, list) else part
        if isinstance(name, str) and name in values:
            written = _written(values[name])
            if written is not None and name not in found:
                found[name] = (part, written)
            continue
        if isinstance(part, list):
            pending.extend(reversed(part[1:]))
    return list(found.values())


def _written(value: object) -> Expression | None:
    """A leaf's plain value as core writes it as an operand, or None for one it cannot write."""
    if isinstance(value, str):
        return literal(value, ConcolicStr)
    if isinstance(value, float):
        return float.__float__(value)
    return operand(value)
