"""A function's blocks, sides and raises as numbered nodes, built from its compiled code."""

from __future__ import annotations

import functools
import types
from collections.abc import Iterable
from dataclasses import dataclass

from pyct.results.blocks import Op, Step, StepKind, blocks_of_code, exits, handler_ranges
from pyct.results.graphs import Pace


@dataclass(frozen=True)
class Graph:
    """The blocks, sides and raises as numbered nodes.

    Nodes below ``len(lines)`` are blocks; the ones above are sides and
    raises, each with its step. ``normal`` is the flow with the raises left out.
    """

    successors: list[list[int]]
    normal: list[list[int]]
    steps: dict[int, Step]
    held: dict[int, frozenset[int]]
    raises: tuple[int, ...]
    entry: int
    yields: dict[int, int]

    @classmethod
    def of(cls, code: types.CodeType, raising: frozenset[tuple[int, int]], pace: Pace) -> Graph:
        blocks, splits = blocks_of_code(code, raising, pace)
        builder = _Builder(blocks)
        for index, block in enumerate(blocks):
            pace.step()
            for target, step in exits(block, blocks, index, splits):
                builder.join(index, builder.block_at(target), step)
        ranges = list(handler_ranges(code, blocks))
        for start, covered in ranges:
            pace.step()
            if blocks[builder.block_at(start)][0].name == "END_ASYNC_FOR":
                builder.ends_an_async_for(start, covered)
        normal = [list(each) for each in builder.successors]
        for start, covered in ranges:
            pace.step()
            if blocks[builder.block_at(start)][0].name != "END_ASYNC_FOR":
                builder.raise_into(start, covered)
        normal += [[] for _ in range(len(builder.successors) - len(normal))]
        yields = {
            index: op.line
            for index, block in enumerate(blocks)
            for op in block
            if op.name == "YIELD_VALUE" and op.line
        }
        steps = builder.steps
        return cls(builder.successors, normal, steps, builder.held(), builder.raises, 0, yields)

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

    def held(self) -> dict[int, frozenset[int]]:
        return {
            index: frozenset(op.line for op in block if op.line)
            for index, block in enumerate(self.blocks)
        }
