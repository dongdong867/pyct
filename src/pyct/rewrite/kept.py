"""Kept rewrites: each condition's rewrite whose input took the wanted side, reused in every later
ask that holds that condition at that side, until one of its inputs takes the other side.

Each use runs the rewrite again, in a child of pyct's process, on the
input whose path that ask extends, since the forks it records depend on
that input; a rewrite that reads an object's fields builds the object
there again, its constructor run once more. It is used only on an input
where each name it reads has the kind it had where it was checked: an
object for a name it reads fields of, plain for any other. A condition
whose rewrite does not run, or records nothing to put in its place, keeps
its own fork in that ask.

A rewrite of the number form (``pyct.rewrite.number``) stands in the same way, but it runs on
a number, and the input its ask declares its values from holds that number: the input's own
when it was built from the rewrite's number with the rewrite's terms, else the input numbered
with those terms at ``START``. Each built parameter's term links it to the number
(``Seed.links``), so the later conditions of the ask are solved on the number. An input holds
one number, so a plan takes the first kept number rewrite it holds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pyct.binding.bind import Seed
from pyct.binding.built import Built
from pyct.branches.plan import Plan
from pyct.core.foundation.branch import Branch, Fact
from pyct.results.causes import Condition
from pyct.results.record import InputRecord
from pyct.rewrite.ask import Recorded, RunRewrite, holding, in_place, recorded, run_on, takes
from pyct.rewrite.condition import Rewrite
from pyct.rewrite.number import START, NumberRewrite


@dataclass(frozen=True)
class Reused:
    """A plan's ask with the kept rewrites in place of their conditions, and those conditions."""

    asked: tuple[Branch | Fact, ...]
    conditions: tuple[Condition, ...]
    # the numbered input the ask declares its values from, when a number rewrite stands in
    origin: Seed | None = None


@dataclass(frozen=True)
class KeptNumber:
    """A kept rewrite of the number form, the number and terms its first input was built with,
    and the type of each built parameter's leaf there."""

    rewrite: NumberRewrite
    built: Built
    kinds: Mapping[str, type]

    def stood(self, origin: Seed, run: RunRewrite) -> tuple[Seed, Recorded] | None:
        """The input numbered for the rewrite and what its condition, run on that number,
        puts in an ask; None when the input fits no number of it, or the run gives no ask."""
        numbered = self._numbered(origin)
        if numbered is None:
            return None
        name = self.rewrite.name
        ran = run(self.rewrite.condition.code, {name: numbered.values[name]})
        items = None if isinstance(ran, str) else recorded(ran, self.rewrite.condition)
        return None if items is None or isinstance(items, str) else (numbered, items)

    def _numbered(self, origin: Seed) -> Seed | None:
        """The input holding the rewrite's number: its own when built from it with the same
        terms, else numbered at ``START``; None for an input built from another number or one
        whose built parameter is no leaf of the type its term gives."""
        if any(origin.leaves.get(param) is not kind for param, kind in self.kinds.items()):
            return None
        built = origin.built
        if built is None:
            return origin.numbered(self.built, START)
        same = built.number == self.built.number and built.terms == self.built.terms
        return origin if same else None


class Kept:
    """The rewrite kept for each condition, with the names it reads, and the method's ``self``
    parameter, None for a target that is no method, which tells an input's objects apart."""

    def __init__(self, self_name: str | None = None) -> None:
        self.rewrites: dict[Condition, Rewrite] = {}
        self.numbers: dict[Condition, KeptNumber] = {}
        self.self_name = self_name

    def keep(self, condition: Condition, rewrite: Rewrite) -> None:
        self.numbers.pop(condition, None)
        self.rewrites[condition] = rewrite

    def keep_number(self, condition: Condition, rewrite: NumberRewrite, first: Seed) -> None:
        """Keep a number rewrite whose ``first`` input, built from its number, took the wanted
        side."""
        built = first.built
        assert built is not None
        kinds = {param: first.leaves[param] for param in built.terms}
        self.rewrites.pop(condition, None)
        self.numbers[condition] = KeptNumber(rewrite, built, kinds)

    def reused(self, plan: Plan, origin: Seed, run: RunRewrite) -> Reused | None:
        """The plan's ask with each kept rewrite the plan holds in its condition's place, each
        run on ``origin``; None when no kept rewrite takes a place in it. A rewrite reading a
        name the input does not hold, or one that does not have the kind there it had where the
        rewrite was checked (``run_on``), takes none, and so does one whose run gives no ask."""
        asked = plan.asked
        used: list[Condition] = []
        for condition, rewrite in self.rewrites.items():
            if not holding(plan, condition):
                continue
            ran = run_on(rewrite, origin, run, self.self_name)
            if ran is None:
                continue
            items = None if isinstance(ran, str) else recorded(ran, rewrite)
            if items is None or isinstance(items, str):
                continue
            asked = in_place(asked, condition, items.items)
            used.append(condition)
        numbered, asked = self._stood(plan, origin, run, asked, used)
        return Reused(asked, tuple(used), numbered) if used else None

    def _stood(
        self,
        plan: Plan,
        origin: Seed,
        run: RunRewrite,
        asked: tuple[Branch | Fact, ...],
        used: list[Condition],
    ) -> tuple[Seed | None, tuple[Branch | Fact, ...]]:
        """The first kept number rewrite the plan holds that stands in, in the ask: the input
        numbered for it, else None, and the ask with its condition's place taken."""
        for condition, kept in self.numbers.items():
            stood = kept.stood(origin, run) if holding(plan, condition) else None
            if stood is not None:
                used.append(condition)
                return stood[0], in_place(asked, condition, stood[1].items)
        return None, asked

    def judged(self, record: InputRecord, conditions: Sequence[Condition]) -> tuple[Condition, ...]:
        """Drop the rewrite of each condition the input, whose ask used it, did not take the
        wanted side of, and name those conditions."""
        dropped = tuple(each for each in conditions if not takes(record, each))
        for condition in dropped:
            self.rewrites.pop(condition, None)
            self.numbers.pop(condition, None)
        return dropped
