"""The check before a rewrite of a condition with a fork is kept: up to ``EXTRA`` more inputs the
solver gives for the rewrite's own ask, each run on the real code. It asks no model.

Each further ask holds what the rewrite's first ask held, and one fork for
each input found before, taken false, that says the values the rewrite's own
forks read are not all as that input had them. A value is one of the input's
leaves, read as ``pyct.binding.bind.access_name`` reads an access, or an item
a key or index read with a literal key reaches in the input's arguments, such
as ``xs[0]`` of a tracked list. It is written as core writes a plain operand;
a value core cannot write as one, such as a str holding a character cvc5
does not, is left out of that fork.

The check does not ask whether the run goes on: its inputs run past the
full-coverage stop (``pyct.run.loop``), so it ends with an answer, and a
spent budget ends it at an ask with no time left or at an input's stop.

An input need not come from ``apply`` alone: ``Making`` makes it from the solver's model, as a
rewrite of the number form builds its parameters from the number the model names
(``pyct.rewrite.number_try``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from pyct.binding.bind import Seed, access_name, leaf_name
from pyct.binding.model import apply
from pyct.branches.plan import Plan
from pyct.core.foundation.branch import READ_HEADS, Branch, Expression, Fact
from pyct.core.numbers.numbers import operand
from pyct.core.strs.str_operands import literal
from pyct.core.strs.strs import ConcolicStr
from pyct.results.record import InputRecord, Stop
from pyct.rewrite.ask import GivenUp, Recorded, reached
from pyct.solver.answer import Answer, Error, Sat, Timeout, Unknown, Unsat
from pyct.solver.literals import is_literal, value

# the inputs the check asks the solver for beyond the rewrite's first
EXTRA = 3
# the heads of a key or index read, whose item the arguments may hold
_READS = frozenset({"[]", *READ_HEADS.values()})
# what a read reaches when the arguments hold no item there
_MISSING = object()


class Solving(Protocol):
    """The run as a rewrite's solver asks see it: the solver's answer to a rewrite's ask, and a
    real input run, aimed at a plan when one is given."""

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


@dataclass(frozen=True)
class Failed:
    """A try that fails, and why."""

    reason: str


@dataclass(frozen=True)
class Ended:
    """A try that ends the condition's tries at this moment, and why."""

    reason: str


# makes the input an answer gives from the solver's model: the input to run, why the try fails,
# why the tries end, or the stop its own run met
type Making = Callable[[Mapping[str, object]], Seed | Failed | Ended | Stop]

# what one of a rewrite's solver asks ended with, when it gave no input that ran
type Unsolved = Stop | Unsat | Unknown | Timeout | Error | Failed | Ended | None


def solved(
    asked: tuple[Branch | Fact, ...], given: GivenUp, around: Solving, making: Making | None = None
) -> Ran | Unsolved:
    """The input the solver gives for ``asked`` alone, from ``given``'s input, and its run on
    the real code aimed at ``given``'s plan; else the stop that run met, the solver's answer
    when it gave no input, or None when no time was left for the ask. ``making`` makes the
    input from the model, as ``apply`` does when None, and may give why no input runs."""
    answer = around.ask(asked, given)
    if not isinstance(answer, Sat):
        return answer
    seed = apply(given.origin, answer.model) if making is None else making(answer.model)
    if not isinstance(seed, Seed):
        return seed
    record = around.run_input(seed, given.plan)
    return record if isinstance(record, Stop) else Ran(seed, record)


def check(
    items: Recorded, first: Ran, given: GivenUp, around: Solving, making: Making | None = None
) -> Checked | Ran | Unsolved:
    """The check of a rewrite whose ask holds ``items`` and whose first input ``first`` took
    the wanted side: ``Checked`` when each further input took it too, or the solver answered
    ``unsat`` for another; else the further input that took the other side, or how a further
    ask ended without one. ``making`` makes each further input, as ``solved`` takes it."""
    ruled_out: list[Branch] = []
    found = first
    for count in range(1, EXTRA + 1):
        fork = _ruled_out(items.items, found.seed)
        ruled_out.extend(() if fork is None else (fork,))
        ran = solved((*items.items, *ruled_out), given, around, making)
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
    for part, written in _values(forks, seed):
        each: Expression = ["==", part, written]
        equal = each if equal is None else ["&", equal, each]
    return None if equal is None else Branch(equal, False, forks[-1].site)


def _values(forks: list[Branch], seed: Seed) -> list[tuple[Expression, Expression]]:
    """Each value the forks read that ``seed`` holds (``_read``), once, in the order the forks
    read them: the part the forks read it with, and its value written as core writes a plain
    operand."""
    known: dict[int, str | None] = {}
    found: dict[str, tuple[Expression, Expression]] = {}
    pending: list[Expression] = [fork.expression for fork in reversed(forks)]
    while pending:
        part = pending.pop()
        name, held = _read(part, seed, known)
        if name is not None:
            written = _written(held)
            if written is not None and name not in found:
                found[name] = (part, written)
            continue
        if isinstance(part, list):
            pending.extend(reversed(part[1:]))
    return list(found.values())


def _read(part: Expression, seed: Seed, known: dict[int, str | None]) -> tuple[str | None, object]:
    """The name and value on ``seed`` of a part that is one of its leaves, or an item a read
    with literal keys reaches in its arguments; no name for any other part."""
    if isinstance(part, str):
        return (part, seed.values[part]) if part in seed.values else (None, None)
    if not isinstance(part, list):
        return None, None
    name = access_name(part, known)
    if name is not None and name in seed.values:
        return name, seed.values[name]
    held = _held(part, seed.args)
    return (None, None) if held is _MISSING else (leaf_name(part), held)


def _held(part: Expression, args: Mapping[str, object]) -> object:
    """The item a chain of key or index reads, each key a literal, reaches from a parameter in
    ``args``; ``_MISSING`` when the chain holds another step or reaches no item there."""
    keys: list[object] = []
    while isinstance(part, list) and len(part) == 3 and part[0] in _READS:
        key = _key(part[2])
        if key is _MISSING:
            return _MISSING
        keys.append(key)
        part = part[1]
    if not isinstance(part, str) or part not in args:
        return _MISSING
    held = args[part]
    for key in reversed(keys):
        held = _item(held, key)
    return held


def _key(part: Expression) -> object:
    """A literal key or index as the value it is, or ``_MISSING`` for any other part."""
    if isinstance(part, int) and not isinstance(part, bool):
        return part
    return value(part) if isinstance(part, str) and is_literal(part) else _MISSING


def _item(container: object, key: object) -> object:
    """The item at ``key`` of a list, tuple or dict, or ``_MISSING`` when it holds none there."""
    if isinstance(container, list | tuple) and isinstance(key, int):
        return container[key] if -len(container) <= key < len(container) else _MISSING
    if isinstance(container, dict) and key in container:
        return container[key]
    return _MISSING


def _written(value: object) -> Expression | None:
    """A leaf's plain value as core writes it as an operand, or None for one it cannot write."""
    if isinstance(value, str):
        return literal(value, ConcolicStr)
    if isinstance(value, float):
        return float.__float__(value)
    return operand(value)
