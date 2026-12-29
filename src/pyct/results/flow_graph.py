"""A function's blocks, sides and raises as numbered nodes, built from its compiled code."""

from __future__ import annotations

import functools
import types
from collections.abc import Iterable
from dataclasses import dataclass

from pyct.results.blocks import (
    RUNS_ON,
    Op,
    Step,
    StepKind,
    blocks_of_code,
    exits,
    handler_ranges,
)
from pyct.results.graphs import Pace
from pyct.results.test_sides import CodeSides


@dataclass(frozen=True)
class Graph:
    """The blocks, sides and raises as numbered nodes.

    Nodes below ``len(lines)`` are blocks; the ones above are sides and
    raises, each with its step. ``normal`` is the flow with the raises left out, but for the
    ones into a ``with``'s exit.
    ``running_on`` is the blocks made only of instructions that always go on,
    and ``tests`` the code's tests, named as an input's record names them.
    """

    successors: list[list[int]]
    normal: list[list[int]]
    steps: dict[int, Step]
    held: dict[int, frozenset[int]]
    raises: tuple[int, ...]
    entry: int
    yields: dict[int, int]
    running_on: frozenset[int]
    tests: CodeSides

    @classmethod
    def of(cls, code: types.CodeType, raising: frozenset[tuple[int, int]], pace: Pace) -> Graph:
        blocks, splits, instructions = blocks_of_code(code, raising, pace)
        builder = _Builder(blocks)
        for index, block in enumerate(blocks):
            pace.step()
            for target, step in exits(block, blocks, index, splits):
                builder.join(index, builder.block_at(target), step)
        normal = builder.handle(list(handler_ranges(code, blocks)), pace)
        return cls(
            successors=builder.successors,
            normal=normal,
            steps=builder.steps,
            held=builder.held(),
            raises=builder.raises,
            entry=0,
            yields=_yields(blocks),
            running_on=_running_on(blocks, pace),
            tests=CodeSides(code, pace.each(instructions)),
        )

    def blocks_of(self, line: int) -> list[int]:
        return self._by_line.get(line, [])

    @functools.cached_property
    def _by_line(self) -> dict[int, list[int]]:
        """Each line's blocks, indexed once."""
        indexed: dict[int, list[int]] = {}
        for block, lines in self.held.items():
            for line in lines:
                indexed.setdefault(line, []).append(block)
        return indexed

    def lines(self) -> set[int]:
        return {line for lines in self.held.values() for line in lines}

    def predecessors(self) -> list[list[int]]:
        before: list[list[int]] = [[] for _ in self.successors]
        for node, following in enumerate(self.successors):
            for each in following:
                before[each].append(node)
        return before


class _Builder:
    """Numbers the nodes as the graph is built."""

    def __init__(self, blocks: list[list[Op]]) -> None:
        self.blocks = blocks
        self.starts = {block[0].offset: index for index, block in enumerate(blocks)}
        self.successors: list[list[int]] = [[] for _ in blocks]
        self.steps: dict[int, Step] = {}
        self.raises: tuple[int, ...] = ()

    def node(self) -> int:
        self.successors.append([])
        return len(self.successors) - 1

    def block_at(self, offset: int) -> int:
        return self.starts[offset]

    def join(self, source: int, target: int, step: Step | None) -> None:
        """Join two nodes, through a side node of its own when the way passes a step."""
        if step is None:
            self.successors[source].append(target)
            return
        side = self.node()
        self.steps[side] = step
        self.successors[source].append(side)
        self.successors[side].append(target)

    def raise_into(self, start: int, covered: Iterable[int]) -> None:
        """One raise node into the handler at ``start``, from every block its range covers."""
        target = self.block_at(start)
        first = next((op.line for op in self.blocks[target] if op.line), None)
        into = self.node()
        self.steps[into] = Step(StepKind.HANDLER, first or 0, 0, True)
        self.raises = (*self.raises, into)
        self.successors[into].append(target)
        for offset in covered:
            self.successors[self.block_at(offset)].append(into)

    def ends_an_async_for(self, start: int, covered: Iterable[int]) -> None:
        """An ``async for``'s end: the loop running out, the false side of its step.

        Python ends the loop by a raise into its END_ASYNC_FOR block; the side is
        the loop's own, at the iterable's column as a plain ``for``'s is.
        """
        target = self.block_at(start)
        ending = self.blocks[target][0]
        into = self.node()
        self.steps[into] = Step(StepKind.CONDITION, ending.line or 0, ending.col or 0, False)
        self.successors[into].append(target)
        for offset in covered:
            self.successors[self.block_at(offset)].append(into)

    def handle(self, ranges: list[tuple[int, list[int]]], pace: Pace) -> list[list[int]]:
        """Join each handler's range to it, and answer the flow with the except clauses' and
        cleanups' raises left out.

        A raise into a ``with``'s exit stays in that flow: the exit is the ``with``'s own
        end, and the line after it that only a suppressed raise reaches is no handler's.
        """
        kinds = {start: self._ends(start) for start, _ in ranges}
        for start, covered in pace.each(ranges):
            if kinds[start] == "async for":
                self.ends_an_async_for(start, covered)
            elif kinds[start] == "with":
                self.raise_into(start, covered)
        normal = [list(each) for each in self.successors]
        for start, covered in pace.each(ranges):
            if kinds[start] is None:
                self.raise_into(start, covered)
        return normal + [[] for _ in range(len(self.successors) - len(normal))]

    def _ends(self, start: int) -> str | None:
        """The statement whose end the handler at ``start`` is, or None for any other."""
        block = self.blocks[self.block_at(start)]
        if block[0].name == "END_ASYNC_FOR":
            return "async for"
        return "with" if any(op.name == "WITH_EXCEPT_START" for op in block) else None

    def held(self) -> dict[int, frozenset[int]]:
        return {
            index: frozenset(op.line for op in block if op.line)
            for index, block in enumerate(self.blocks)
        }


def _yields(blocks: list[list[Op]]) -> dict[int, int]:
    """Each block that holds a yield, and the yield's line."""
    return {
        index: op.line
        for index, block in enumerate(blocks)
        for op in block
        if op.name == "YIELD_VALUE" and op.line
    }


def _running_on(blocks: list[list[Op]], pace: Pace) -> frozenset[int]:
    return frozenset(
        index
        for index, block in enumerate(pace.each(blocks))
        if all(op.name in RUNS_ON for op in block)
    )
