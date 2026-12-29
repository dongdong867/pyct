"""What the inputs' records say about each test of one function's flow: whether it ran, and
which of its sides an input took.

The sides each input recorded say both (``results.test_sides``). A test the record says
nothing about, such as one an input ran in code pyct cannot match with the source's, is
read from the forks recorded at its site, and with none it is not named.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable

from pyct.results.blocks import Step, StepKind
from pyct.results.test_sides import JumpTest, Side
from pyct.results.way import Flow, Fork

# a site, as a fork records it: its line, its column, and whether it is an operation's before
# a raise
type Site = tuple[int, int, bool]
# one test of the source: its site, and what tells it from another there (`blocks.Jump`), so
# the copies the compiler made of it are one
type Test = tuple[Site, tuple[object, ...]]


class Taken:
    """One function's side nodes, matched with the sides the inputs took."""

    def __init__(self, flow: Flow, sides: Iterable[Side], forks: Iterable[Fork]) -> None:
        self._flow = flow
        self._sides = frozenset(flow.pace.each(sides))
        self._forks: dict[Site, set[bool]] = {}
        for line, col, side, raising in flow.pace.each(forks):
            self._forks.setdefault((line, col, raising), set()).add(side)
        self._nodes = self._matched()

    def nodes(self, sides: Iterable[Side]) -> frozenset[int]:
        """The side nodes these sides took."""
        pace = self._flow.pace
        return frozenset(node for side in pace.each(sides) for node in self._nodes.get(side, ()))

    def untaken(self, node: int) -> bool:
        """Whether the node's test ran and no input took this side of it, asked once the sides
        of each `in` and `is` test read as they are named (``senses``)."""
        step = self._flow.step(node)
        taken = self._by_test.get(_test(step), set())
        if step.jump is None and not step.raising and not taken:
            # an `async for`'s end is no test, so no input records a side of it: with no fork
            # there, its side no input ran is one no input is shown to have taken
            return True
        return bool(taken) and step.side not in taken

    def _matched(self) -> dict[Side, list[int]]:
        """Each side an input's record can name here, and the side nodes it takes: the copies
        of one test of the source share their key only when the compiler wrote them alike."""
        unsure = self._unsure_places()
        matched: dict[Side, list[int]] = {}
        for node, step in self._flow.pace.each(self._flow.sides().items()):
            if step.jump is None:
                continue
            test = self._flow.tests.test_at(step.jump.offset)
            if test is not None and _place(test) not in unsure:
                matched.setdefault(Side(test, step.jump.jumped), []).append(node)
        return matched

    def _unsure_places(self) -> frozenset[tuple[object, ...]]:
        """The places whose numbers may name other tests here than in the code that ran: the
        two hold different counts, and a test here is written twice, as in a `finally` body,
        where an `any` written out in place then comes between the copies."""
        ran = {_place(side.test): side.test.at_place for side in self._flow.pace.each(self._sides)}
        unsure: set[tuple[object, ...]] = set()
        copies: dict[Test, set[int]] = {}
        for step in self._flow.pace.each(self._flow.sides().values()):
            if step.jump is None:
                continue
            test = self._flow.tests.test_at(step.jump.offset)
            if test is None or ran.get(_place(test), test.at_place) == test.at_place:
                continue
            held = copies.setdefault(_test(step), set())
            held.add(step.jump.offset)
            if len(held) > 1:
                unsure.add(_place(test))
        return frozenset(unsure)

    @functools.cached_property
    def _by_test(self) -> dict[Test, set[bool]]:
        """The sides an input took at each test, read once, when first asked: after the sides of
        each `in` and `is` test are read as they are named.

        A fork at a site says a side too, where the site holds one test or the record says
        nothing about any test there.
        """
        steps = self._flow.sides()
        taken: dict[Test, set[bool]] = {}
        at_site: dict[Site, set[Test]] = {}
        for step in self._flow.pace.each(steps.values()):
            if step.kind is StepKind.CONDITION:
                taken.setdefault(_test(step), set())
                at_site.setdefault(_test(step)[0], set()).add(_test(step))
        for side in self._flow.pace.each(self._sides):
            for node in self._nodes.get(side, ()):
                taken.setdefault(_test(steps[node]), set()).add(steps[node].side)
        for site, tests in self._flow.pace.each(at_site.items()):
            if len(tests) == 1 or not any(taken[test] for test in tests):
                for test in tests:
                    taken[test] |= self._forks.get(site, set())
        return taken


def _test(step: Step) -> Test:
    value = () if step.jump is None else step.jump.value
    return (step.line, step.col, step.raising), value


def _place(test: JumpTest) -> tuple[object, ...]:
    """A test's place as its key names it, without its number among the tests there."""
    return (test.function, test.first_line, test.line, test.col)
