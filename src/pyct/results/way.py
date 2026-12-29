"""A line's way: the conditions every run of its function passes to reach the line.

Read from the compiled code, not the source, so an early ``return`` counts:
the lines after ``if x: return`` need the test's false side, which the
nesting of the source does not show (decision
why-missed-first-untaken-condition-from-control-flow). A function's flow
is its basic blocks joined by their jumps. A raise into an ``except`` block,
a ``finally`` or the cleanup Python compiles for a ``with``, a
comprehension or an ``await`` is one node, reached from every block the
handler's range covers, so a guard around a ``try`` guards its handler too.
A condition's two sides are nodes of their own between its block and the
next, so "every run passes this side" is "this node dominates the line".

Why a line was missed is searched back from it through the nodes no input
ran (``Flow.stops``), until the search meets code one did.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from pyct.results.blocks import Step, StepKind
from pyct.results.flow_graph import Graph
from pyct.results.graphs import (
    Pace,
    dominators,
    intersect,
    never,
    postorder,
    strictly_after,
)
from pyct.results.test_sides import CodeSides


@dataclass(frozen=True)
class Place:
    """A step as a walk meets it: the side's node, and the node the side leaves."""

    step: Step
    node: int
    source: int


@dataclass(frozen=True)
class Stop:
    """What a search back from a node through code no input ran stops at: the first side, in
    test order, of a test no input took that side of, whether it went back through a raise
    into a handler, and whether it met a run that stopped: a block one did run, straight before
    code none did, with no side of a test that ran between them to say why. A test its block
    ran before and no input recorded raised before it was tested."""

    side: int | None = None
    raised: bool = False
    cut: bool = False


# a fork as the flow reads it: its line and column, the side it took, and whether it is an
# operation's before a raise
type Fork = tuple[int, int, bool, bool]


class Flow:
    """One function's blocks, sides and raises, with who dominates whom.

    ``raising`` holds the positions, ``(line, col)``, where a run recorded
    a fork before an operation that may raise; the instruction there is a
    condition whose true side goes on to the next instruction.
    """

    def __init__(
        self,
        code: types.CodeType,
        raising: frozenset[tuple[int, int]],
        late: Callable[[float], bool] = never,
    ) -> None:
        self.pace = Pace(late)
        graph = Graph.of(code, raising, self.pace)
        self._graph = graph
        pace = self.pace
        order = postorder(graph.successors, graph.entry, pace=pace)
        self._order = {n: at for at, n in enumerate(order)}
        self._idom = dominators(graph.successors, graph.entry, self._order, pace)
        self._normal = frozenset(postorder(graph.normal, graph.entry, pace=pace))
        # one line's searches, kept while its cause is worked out: kept for every line they
        # would grow as lines times nodes
        self._reaching_lines: dict[int, frozenset[int]] = {}
        self._towards: dict[int, frozenset[int]] = {}

    def sides(self) -> dict[int, Step]:
        """Each side's node and its step, a raise's too."""
        return dict(self._graph.steps)

    @property
    def tests(self) -> CodeSides:
        """The code's tests, named as an input's record names them."""
        return self._graph.tests

    def swap(self, nodes: Iterable[int]) -> None:
        """Read each of these sides as the other, before a fork marks one (`_proved_by`)."""
        assert "_proved_by" not in vars(self), "a fork was marked before the sides were read"
        steps = self._graph.steps
        steps.update({node: replace(steps[node], side=not steps[node].side) for node in nodes})

    def way(self, line: int) -> tuple[Step, ...]:
        """The steps every run takes to reach ``line``, in the order it takes them."""
        return tuple(place.step for place in self.places(line))

    def places(self, line: int) -> tuple[Place, ...]:
        """The way's steps as places, in the order a run meets them."""
        return tuple(self._place(node) for node in self.chain(line) if node in self._graph.steps)

    def chain(self, line: int) -> list[int]:
        """Every node every run passes on its way to ``line``, the function's entry first."""
        meet = self._meet_of(self._holders(line))
        return [] if meet is None else list(reversed(self._up(meet)))

    def deepest(self, line: int, passed: frozenset[int]) -> int | None:
        """The deepest node on the way to ``line`` that is in ``passed``, which holds every
        node that dominates one of its own, as ``marked`` returns them."""
        node = self._meet_of(self._holders(line))
        while node is not None and node not in passed:
            self.pace.step()
            node = None if node == self._graph.entry else self._idom[node]
        return node

    def marked(
        self, lines: Iterable[int], forks: Iterable[Fork], sides: Iterable[int] = ()
    ) -> frozenset[int]:
        """The nodes a run passed, as far as covered lines, recorded forks and the side nodes it
        is recorded to have taken prove it.

        A line proves the nodes that dominate every block that holds it; a fork
        proves the side it took, or, for an operation that raised, its block.
        """
        found: set[int] = set()
        for line in set(lines):
            self.pace.step()
            self._mark_up(self._meet_of(self._holders(line)), found)
        for fork in set(forks):
            self.pace.step()
            self._mark_up(self._meet_of(self._proved_by.get(fork, [])), found)
        for node in sides:
            self.pace.step()
            if node in self._idom:
                self._mark_up(node, found)
        return frozenset(found)

    def _mark_up(self, node: int | None, found: set[int]) -> None:
        """Add ``node`` and every node that dominates it, stopping at one already found:
        everything above that is found too, so a run's lines cost its path, not its depth."""
        while node is not None and node not in found:
            self.pace.step()
            found.add(node)
            node = None if node == self._graph.entry else self._idom[node]

    def ran(self, covered: frozenset[int], passed: frozenset[int]) -> frozenset[int]:
        """The nodes some input ran, as far as the run shows: those it passed, the function's
        entry, and on from each by the one way it goes (``_went_on``)."""
        found = set(passed) | {self._graph.entry}
        pending = list(found)
        while pending:
            self.pace.step()
            for node in self._went_on(pending.pop(), covered):
                if node not in found:
                    found.add(node)
                    pending.append(node)
        return frozenset(found)

    def _went_on(self, node: int, covered: frozenset[int]) -> list[int]:
        """Where a run of ``node`` is shown to have gone on: a side to its block, and a block
        with one way out to the next, when it always goes on or the next one's own lines ran."""
        graph = self._graph
        if node in graph.steps:
            return graph.successors[node]
        plain = [each for each in graph.successors[node] if each not in graph.raises]
        if len(plain) != 1 or plain[0] in graph.steps:
            return []
        lines = graph.held[plain[0]]
        # a line an earlier block holds too does not prove this one ran, as a `with`'s line
        # does not prove its normal exit did
        new = lines <= covered and any(
            graph.blocks_of(line)[0] == plain[0] and line not in graph.held[node] for line in lines
        )
        return plain if new or node in graph.running_on else []

    def stops(self, ran: frozenset[int], untaken: Callable[[int], bool]) -> dict[int, Stop]:
        """For each node no input ran, what a search back from it stops at; ``untaken`` says
        whether a side node's test ran and no input took that side.

        Every node at once, so a function's lines cost one walk of its flow and not one search
        each: a node takes what its ways in from unrun code stop at, and adds what stops on
        the ways in from code that ran. A node's stop only ever gains an earlier side or a
        raise, so the walk ends.
        """
        found: dict[int, Stop] = {}
        unrun = self._idom.keys() - ran
        pending = sorted(unrun, key=self._order.__getitem__)
        while pending:
            self.pace.step()
            node = pending.pop()
            stop = self._stop_at(node, ran, untaken, found)
            if stop != found.get(node, Stop()):
                found[node] = stop
                pending.extend(each for each in self._graph.successors[node] if each in unrun)
        return found

    def _stop_at(
        self,
        node: int,
        ran: frozenset[int],
        untaken: Callable[[int], bool],
        found: dict[int, Stop],
    ) -> Stop:
        """What a search back from an unrun node stops at, from what is ``found`` for the nodes
        before it. A raise into a handler, or an except clause's match, goes back no further
        when code that ran could have made it: the raise is what never came."""
        step = self._graph.steps.get(node)
        handler = step is not None and step.kind is StepKind.HANDLER
        before = self._predecessors[node]
        if handler and any(each in ran for each in self.pace.each(before)):
            return Stop(raised=True)
        stop = Stop(raised=handler)
        for each in before:
            self.pace.step()
            if each not in ran:
                stop = self._first(stop, found.get(each, Stop()))
            elif step is not None and untaken(node):
                stop = self._first(stop, Stop(side=node))
            elif each not in self._graph.steps:
                stop = self._first(stop, Stop(cut=True))
        return stop

    def _first(self, one: Stop, other: Stop) -> Stop:
        """Two searches' stops as one: the side earlier in test order, and what either met."""
        sides = [each for each in (one.side, other.side) if each is not None]
        side = min(sides, key=self._tested_before, default=None)
        return Stop(side, one.raised or other.raised, one.cut or other.cut)

    def stop_of(self, line: int, stops: dict[int, Stop]) -> Stop:
        """What a search back from the line stops at, over every block that holds it."""
        return functools.reduce(
            self._first, (stops.get(block, Stop()) for block in self._holders(line)), Stop()
        )

    def step(self, node: int) -> Step:
        """A side node's step."""
        return self._graph.steps[node]

    def only_in_handlers(self, line: int) -> bool:
        """Whether only a raise reaches ``line``: no block that holds it runs without one."""
        holders = self._graph.blocks_of(line)
        return bool(holders) and not any(block in self._normal for block in holders)

    def yield_lines(self) -> frozenset[int]:
        """The lines that hold a yield: a ``yield``, a ``yield from`` or an ``await``."""
        return frozenset(self._graph.yields.values())

    def reaching_lines(self, line: int) -> frozenset[int]:
        """The lines a run can go on from to ``line``, found by one search back from it."""
        if line not in self._reaching_lines:
            held = self._graph.held
            toward = self._toward(line) - set(self._holders(line))
            self._reaching_lines = {
                line: frozenset(at for node in toward for at in held.get(node, ()))
            }
        return self._reaching_lines[line]

    def last_among(self, ran: frozenset[int]) -> frozenset[int]:
        """The lines of ``ran`` that no other line of ``ran`` comes strictly after.

        Strictly after is a later part of the flow a run cannot come back from:
        lines in one loop are not after each other, and a line is not after
        itself though Python compiles it into several blocks, as an ``await``.
        One pass forward and one back over the flow's loops taken as single
        parts, with each part's lines as the bits of an int.
        """
        part, following, preceding = self._parts
        lines = sorted(ran)
        each_line = self.pace.each
        parts_of = {
            line: {part[b] for b in self._holders(line) if b in part} for line in each_line(lines)
        }
        held = [0] * len(following)
        for at, line in enumerate(each_line(lines)):
            for each in parts_of[line]:
                held[each] |= 1 << at
        later = [0] * len(following)
        for each in reversed(range(len(following))):
            self.pace.step()
            for next_ in following[each]:
                later[each] |= held[next_] | later[next_]
        earlier = [0] * len(following)
        for each in range(len(following)):
            self.pace.step()
            for back in preceding[each]:
                earlier[each] |= held[back] | earlier[back]
        return frozenset(
            line
            for at, line in enumerate(each_line(lines))
            if not strictly_after(parts_of[line], (held, later, earlier)) & ~(1 << at)
        )

    @functools.cached_property
    def _parts(self) -> tuple[dict[int, int], list[set[int]], list[set[int]]]:
        """Each reachable node's strongly connected part, numbered in the order a run meets
        them, and each part's following and preceding parts (Kosaraju's two passes)."""
        part = self._part_of()
        count = max(part.values(), default=-1) + 1
        following: list[set[int]] = [set() for _ in range(count)]
        preceding: list[set[int]] = [set() for _ in range(count)]
        graph = self._graph
        for node, at in part.items():
            self.pace.step()
            for next_ in graph.successors[node]:
                if part.get(next_, at) != at:
                    following[at].add(part[next_])
                    preceding[part[next_]].add(at)
        return part, following, preceding

    def _part_of(self) -> dict[int, int]:
        """Each reachable node's strongly connected part, numbered in the order a run meets
        them: Kosaraju's second pass, back from each node in the order the flow finishes them."""
        before = self._predecessors
        part: dict[int, int] = {}
        number = -1
        for root in sorted(self._order, key=self._order.__getitem__, reverse=True):
            if root in part:
                continue
            number += 1
            part[root] = number
            stack = [root]
            while stack:
                self.pace.step()
                node = stack.pop()
                for back in before[node]:
                    if back in self._order and back not in part:
                        part[back] = number
                        stack.append(back)
        return part

    def straight(self, start: int, line: int) -> bool:
        """Whether a run that ran ``start`` goes on to ``line`` with no condition, no raise and
        no yield between them, so only a raise or an ending could keep it from the line.

        From every block that holds ``start``: a line such as a ternary's holds
        the blocks on both sides of its test, and a run in the first may not
        have gone on at all. A frame can stay at a yield, so a run stops there.
        """
        ends = set(self._holders(line))
        holders = self._holders(start)
        return bool(holders) and all(
            ends.intersection(postorder(self._plain, *self._plain[block], pace=self.pace))
            for block in holders
        )

    @functools.cached_property
    def _plain(self) -> list[list[int]]:
        """Each node's successors a run reaches with no condition, no raise and no yield."""
        graph = self._graph
        return [
            [] if node in graph.yields else [each for each in following if each not in graph.steps]
            for node, following in enumerate(graph.successors)
        ]

    def run_of(self, line: int) -> tuple[int, ...]:
        """The first block of the straight run that holds ``line``: its lines share a cause.

        A block whose one way in is the one plain way out of the block before
        it, with no condition or yield between, is reached exactly when that
        block goes on, so every line along such a run has the same way, and a
        search back from any of them meets the same code. A raise out of the
        block before is no way in.
        """
        holders = self._holders(line)
        if len(holders) != 1:
            return tuple(sorted(holders))
        block = holders[0]
        before = self._predecessors
        blocks = [node for node in before[block] if node not in self._graph.steps]
        while len(before[block]) == 1 and len(blocks) == 1 and self._plain[blocks[0]] == [block]:
            block = blocks[0]
            blocks = [node for node in before[block] if node not in self._graph.steps]
        return (block,)

    @functools.cached_property
    def _proved_by(self) -> dict[Fork, list[int]]:
        """Each fork the code can record, and the nodes it proves: the side it took, or, for an
        operation that raised, its block, the side's one predecessor. Built once, read per fork."""
        proved: dict[Fork, list[int]] = {}
        before = self._predecessors
        for node, step in self._graph.steps.items():
            self.pace.step()
            if step.kind is not StepKind.CONDITION:
                continue
            proved.setdefault((step.line, step.col, step.side, step.raising), []).append(node)
            if step.raising:
                proved.setdefault((step.line, step.col, False, True), []).append(before[node][0])
        return proved

    @functools.cached_property
    def _predecessors(self) -> list[list[int]]:
        return self._graph.predecessors()

    def raises_toward(self, line: int) -> frozenset[int]:
        """The raise nodes entered from a block ``line`` can still be reached from."""
        toward = self._toward(line)
        before = self._predecessors
        return frozenset(r for r in self._graph.raises if toward.intersection(before[r]))

    def _place(self, node: int) -> Place:
        return Place(self._graph.steps[node], node, self._idom[node])

    def _holders(self, line: int) -> list[int]:
        return [block for block in self._graph.blocks_of(line) if block in self._idom]

    def _meet_of(self, nodes: list[int]) -> int | None:
        reachable = [node for node in nodes if node in self._idom]
        if not reachable:
            return None
        return functools.reduce(
            lambda a, b: intersect(a, b, self._idom, self._order, self.pace), reachable
        )

    def _up(self, node: int) -> list[int]:
        """``node`` and every node that dominates it, nearest first."""
        found = [node]
        while node != self._graph.entry:
            node = self._idom[node]
            found.append(node)
        return found

    def _toward(self, line: int) -> frozenset[int]:
        if line not in self._towards:
            self._towards = {
                line: frozenset(postorder(self._predecessors, *self._holders(line), pace=self.pace))
            }
        return self._towards[line]

    def _tested_before(self, node: int) -> tuple[int, int]:
        """Test order: the node a side leaves, earliest first, then the side's own number."""
        return (-self._order[self._idom[node]], node)
