"""The check before a rewrite of a condition with a fork is kept: up to ``EXTRA`` more inputs the
solver gives for the rewrite's own ask, each run on the real code. It asks no model.

Each further ask holds what the rewrite's first ask held, and one fork for each input found
before, taken false, that says the values the rewrite's own forks read are not all as that
input had them.

An input built from a number (``Making``) can repeat an earlier one, as ``str(n // 100)`` does
for most numbers. A repeat does not run and is not counted. The solver is then asked for a
number that builds an input none of the earlier ones is, by each built parameter's term.
``unsat`` there after one input fails the try, and after more keeps the rewrite.

The check does not ask whether the run goes on: its inputs run past the full-coverage stop
(``pyct.run.loop``), so it ends with an answer.

The solver's ``unsat`` for another input shows that the rewrite holds for no further one only when
nothing the rewrite's run recorded says that the ask leaves one out (``_leaves_none_out``). A
rewrite shown to hold for one input is fixed. For a condition with no fork, which gets no check,
``only_input`` asks for that alone.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from pyct.binding.bind import Seed, access_name, leaf_name
from pyct.binding.model import apply
from pyct.branches.plan import Plan
from pyct.core.foundation.branch import READ_HEADS, Branch, Expression, Fact
from pyct.core.foundation.str_operands import literal
from pyct.core.numbers.numbers import operand
from pyct.core.strs.strs import ConcolicStr
from pyct.results.record import InputRecord, Stop
from pyct.rewrite.ask import GivenUp, Recorded, reached
from pyct.rewrite.outcomes import BUDGET_SPENT, TryEnded, TryFailed
from pyct.solver.answer import Answer, Error, Sat, Timeout, Unknown, Unsat
from pyct.solver.literals import is_literal, value

# the inputs the check asks the solver for beyond the rewrite's first
EXTRA = 3
# why a try fails when its built inputs are all one: no number gives any term another value
SAME_INPUT = "every number builds the same input"
# why it fails when the terms cannot show that, as for a parameter that has none
NO_OTHER_INPUT = "pyct finds no number that builds another input"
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
    included and none counted twice, and whether the solver showed that the rewrite holds for no
    further input. Inputs that differ only in values the rewrite does not read count as one."""

    inputs: int
    no_further: bool

    @property
    def fixed(self) -> bool:
        """Whether the solver showed that the rewrite holds for one input only, as far as what
        the rewrite's run recorded says (``_leaves_none_out``)."""
        return self.inputs == 1 and self.no_further


class Making(Protocol):
    """Makes the input an answer gives from the solver's model by building parameters from the
    number in it, or says why the try fails or ends."""

    @property
    def number(self) -> str:
        """The number's name."""
        ...

    @property
    def built(self) -> tuple[str, ...]:
        """The parameters it builds."""
        ...

    def __call__(self, model: Mapping[str, object]) -> Seed | TryFailed | TryEnded: ...


def solved(
    asked: tuple[Branch | Fact, ...],
    given: GivenUp,
    around: Solving,
    making: Making | None = None,
) -> Ran | Unsat | TryFailed | TryEnded:
    """The input the solver gives for ``asked`` alone (``_answered``), and its run on the real
    code aimed at ``given``'s plan; else the solver's ``unsat``, or why the try fails or ends."""
    seed = _answered(asked, given, around, making)
    return _run(seed, given, around) if isinstance(seed, Seed) else seed


def _answered(
    asked: tuple[Branch | Fact, ...],
    given: GivenUp,
    around: Solving,
    making: Making | None,
    after: str = "",
) -> Seed | Unsat | TryFailed | TryEnded:
    """The input the solver gives for ``asked`` alone, from ``given``'s input, before it runs;
    else the solver's ``unsat``, or why the try fails or ends, a reason from the solver's answer
    ending in ``after``. ``making`` makes the input from the model, as ``apply`` does when
    None."""
    answer = around.ask(asked, given)
    if answer is None:
        return TryEnded(BUDGET_SPENT)
    if isinstance(answer, Unsat):
        return answer
    if not isinstance(answer, Sat):
        return _gave_no_input(answer, after)
    return apply(given.origin, answer.model) if making is None else making(answer.model)


def _run(seed: Seed, given: GivenUp, around: Solving) -> Ran | TryEnded:
    record = around.run_input(seed, given.plan)
    return TryEnded(record.reason) if isinstance(record, Stop) else Ran(seed, record)


def _gave_no_input(answer: Unknown | Timeout | Error, after: str) -> TryFailed:
    if isinstance(answer, Error):
        return TryFailed(f"the solver failed: {answer.detail}")
    said = f"the solver answered {type(answer).__name__.lower()}{after}"
    return TryFailed(said, solver_gave_up=True)


def check(
    items: Recorded, first: Ran, given: GivenUp, around: Solving, making: Making | None = None
) -> Checked | Ran | TryFailed | TryEnded | None:
    """The check of a rewrite whose ask holds ``items`` and whose first input ``first`` took
    the wanted side: ``Checked`` when each further input took it too, or the solver answered
    ``unsat`` for another; None when an input holds no value the rewrite's forks read that can
    rule it out, so no further ask would give another input; else the further input that took
    the other side, or why the try fails or ends. ``making`` makes each further input, as
    ``solved`` takes it. Each of the ``EXTRA`` further inputs takes one ask, and with ``making``
    a second when the first repeats an input."""
    asked = items.items
    # each input the solver gave, a repeat included, and those that ran
    seeds, inputs = [first.seed], [first.seed]
    while len(inputs) <= EXTRA:
        ruled_out = [_ruled_out(asked, seed) for seed in seeds]
        forks = [fork for fork in ruled_out if fork is not None]
        if len(forks) < len(ruled_out):
            return None
        seed = _answered((*asked, *forks), given, around, making, " for another input")
        if isinstance(seed, Unsat):
            return Checked(len(inputs), _leaves_none_out(items, first.seed))
        if making is not None and isinstance(seed, Seed) and _repeats(seed, inputs, making):
            seeds.append(seed)
            other = _Other(items, tuple(inputs), _followed(seeds, making), making)
            seed = other.found(given, around)
        if not isinstance(seed, Seed):
            return seed
        ran = _run(seed, given, around)
        if not isinstance(ran, Ran) or not reached(ran.record, given):
            return ran
        seeds.append(seed)
        inputs.append(seed)
    return Checked(len(inputs), False)


def only_input(items: Recorded, first: Seed, given: GivenUp, around: Solving) -> bool:
    """Whether the solver shows that a rewrite whose ask holds ``items`` holds for no input but
    ``first``, by one ask for another, whose input does not run. False with no ask when its
    ``unsat`` would not show that, and on any other answer or none."""
    ruled_out = _ruled_out(items.items, first)
    if ruled_out is None or not _leaves_none_out(items, first):
        return False
    return isinstance(around.ask((*items.items, ruled_out), given), Unsat)


def _leaves_none_out(items: Recorded, seed: Seed) -> bool:
    """Whether nothing the rewrite's run recorded says that the ask, with ``seed`` ruled out
    (``_ruled_out``), leaves out another input the rewrite could hold for: the run recorded
    nothing outside the rewrite's own code (``Recorded.left_out``), the ask holds nothing before
    the rewrite's own branch but sides that did not raise, since the rewrite may hold on the
    other side of a fork, and that branch reads only values that rule ``seed`` out, not a list's
    length.

    An ``unsat`` then rests on the solver's reading of what the run recorded, not on Python's
    own answers: a value pyct lost without recording it, or an operation the solver reads
    otherwise than Python runs it, can still hide an input."""
    if items.left_out:
        return False
    own = [item for item in items.items if isinstance(item, Branch)][-1]
    if any(not item.raising for item in items.items if item is not own):
        return False
    return all(_written(held) is not None for _, _, held in _reads([own], seed))


def _repeats(seed: Seed, inputs: Sequence[Seed], making: Making) -> bool:
    """Whether an earlier input holds the same value of the same type for each built parameter,
    a NaN the same as a NaN and ``0.0`` other than ``-0.0``: whether they write the same JSON."""

    def written(each: Seed) -> str:
        return json.dumps([each.args[param] for param in making.built])

    return written(seed) in map(written, inputs)


def _followed(seeds: Sequence[Seed], making: Making) -> tuple[str, ...]:
    """The built parameters with one term on every number the solver gave, each of whose values
    core can write. A term that differs between two numbers holds a value pyct lost, so it says
    nothing of a third. One that is the same on every number seen may still have lost a part that
    shows on a later number, as ``"abc"[:n // 100]`` does."""
    first = seeds[0].terms
    return tuple(
        param
        for param in making.built
        if param in first
        and all(seed.terms.get(param) == first[param] for seed in seeds)
        and all(_written(seed.args[param]) is not None for seed in seeds)
    )


@dataclass(frozen=True)
class _Other:
    """The ask for a number that meets the rewrite's ``items`` and builds an input that is none
    of ``inputs``, those that ran, told apart by the terms of the ``followed`` parameters."""

    items: Recorded
    inputs: tuple[Seed, ...]
    followed: tuple[str, ...]
    making: Making

    def found(self, given: GivenUp, around: Solving) -> Seed | Checked | TryFailed | TryEnded:
        """The input of that number; with none, or no followed parameter to ask by, how the
        check ends (``_none``). An input that repeats all the same, where a build does not do
        what its term says, fails the try."""
        if not self.followed:
            return self._none()
        site = next(item.site for item in reversed(self.items.items) if isinstance(item, Branch))
        others = [Branch(self._is(seed), False, site) for seed in self.inputs]
        after = " for a number that builds another input"
        seed = _answered((*self.items.items, *others), given, around, self.making, after)
        if isinstance(seed, Unsat):
            return self._none()
        if isinstance(seed, Seed) and _repeats(seed, self.inputs, self.making):
            number = f"{self.making.number} = {seed.values[self.making.number]}"
            return TryFailed(f"the solver's {number} for another input builds an earlier one again")
        return seed

    def _is(self, seed: Seed) -> Expression:
        """The expression that says each followed parameter's term has its value on ``seed``."""
        return _all([_has(seed.terms[param], seed.args[param]) for param in self.followed])

    def _none(self) -> Checked | TryFailed:
        """How the check ends when no number builds another input as far as the terms say. They
        say it of the whole input only when every built parameter is followed."""
        shown = self.followed == self.making.built
        if len(self.inputs) > 1:
            no_further = shown and _leaves_none_out(self.items, self.inputs[0])
            return Checked(len(self.inputs), no_further)
        return TryFailed(SAME_INPUT if shown else NO_OTHER_INPUT)


def _has(term: Expression, value: object) -> Expression:
    """The expression that says ``term`` is ``value`` itself: a NaN, which equals nothing, by
    ``isnan``, and a zero, which equals the one of the other sign, by its sign too."""
    if isinstance(value, float) and math.isnan(value):
        return ["isnan", term]
    equal: Expression = ["==", term, _written(value)]
    if isinstance(value, float) and value == 0:
        return ["&", equal, ["==", ["copysign", 1.0, term], math.copysign(1.0, value)]]
    return equal


def _all(parts: Sequence[Expression]) -> Expression:
    """The expression that says every one of ``parts``, one at least."""
    first, *rest = parts
    return functools.reduce(lambda said, part: ["&", said, part], rest, first)


def _ruled_out(items: tuple[Branch | Fact, ...], seed: Seed) -> Branch | None:
    """The fork, taken false, whose expression says each value the rewrite's own forks read is
    as it was on ``seed``, at the site of the rewrite's own branch; None when it reads none
    that ``seed`` holds as a leaf and core can write."""
    forks = [item for item in items if isinstance(item, Branch)]
    equal: list[Expression] = [["==", part, written] for part, written in _values(forks, seed)]
    return Branch(_all(equal), False, forks[-1].site) if equal else None


def _values(forks: list[Branch], seed: Seed) -> list[tuple[Expression, Expression]]:
    """Each value the forks read that ``seed`` holds and core can write, once, in the order the
    forks read them: the part the forks read it with, and its value written as core writes a plain
    operand."""
    found: dict[str, tuple[Expression, Expression]] = {}
    for name, part, held in _reads(forks, seed):
        written = _written(held)
        if written is not None and name not in found:
            found[name] = (part, written)
    return list(found.values())


def _reads(forks: list[Branch], seed: Seed) -> Iterator[tuple[str, Expression, object]]:
    """Each part the forks read that ``seed`` holds (``_read``), in the order the forks read them,
    with its name and value."""
    known: dict[int, str | None] = {}
    pending: list[Expression] = [fork.expression for fork in reversed(forks)]
    while pending:
        part = pending.pop()
        name, held = _read(part, seed, known)
        if name is not None:
            yield name, part, held
        elif isinstance(part, list):
            pending.extend(reversed(part[1:]))


def _read(part: Expression, seed: Seed, known: dict[int, str | None]) -> tuple[str | None, object]:
    """The name and value on ``seed`` of a part that is one of its leaves, an item a read with
    literal keys reaches in its arguments, or a list, tuple or dict argument read whole; no name
    for any other part."""
    if isinstance(part, str):
        if part in seed.values:
            return part, seed.values[part]
        whole = isinstance(seed.args.get(part), list | tuple | dict)
        return (part, seed.args[part]) if whole else (None, None)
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
