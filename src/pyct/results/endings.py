"""How each input ended on its way to a line no input ran, read from its lines, forks and
sides."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, field

from pyct.results.graphs import OutOfTimeError
from pyct.results.test_sides import Side
from pyct.results.way import Flow, Fork


@dataclass(frozen=True)
class Input:
    """One input as a file's flow reads it: its lines, its forks there, how it ended, and the
    sides it took at tests."""

    lines: frozenset[int]
    forks: tuple[Fork, ...]
    failed: bool
    sides: frozenset[Side] = frozenset()


@dataclass
class Endings:
    """One function's inputs, read for how each ended before a line.

    ``passed`` holds the nodes the run proves some input passed, ``nodes`` gives the side
    nodes the sides of one input took, and ``late`` says the analysis's stop has come.
    """

    flow: Flow
    inputs: tuple[Input, ...]
    passed: frozenset[int]
    nodes: Callable[[frozenset[Side]], frozenset[int]]
    late: Callable[[], bool]
    _lasts: dict[tuple[frozenset[int], tuple[int, ...]], list[int]] = field(default_factory=dict)

    def any_ended(self, line: int) -> bool:
        """Whether an input that went as far toward ``line`` as any did ended before it: it
        failed, left the frame by a raise its caller caught, or caught a raise it entered
        from a block the line can still be reached from."""
        frontier = self.flow.deepest(line, self.passed)
        away = self.flow.raises_toward(line)
        inputs = zip(self.flow.pace.each(self.inputs), self._marks, strict=True)
        return any(
            each.failed or bool(marked & away) or self._raised_out(each, line)
            for each, marked in inputs
            if frontier is None or frontier in marked
        )

    def left_at_yield(self, line: int) -> int | None:
        """The line of the yield an input was left at on its way to the line, if one was.

        The input did not end, and the last line it ran toward the line holds a
        yield: its frame stopped there and never came back, because its caller
        stopped asking for values.
        """
        yields = self.flow.yield_lines()
        found = [
            last
            for each in self.inputs
            if not each.failed
            for last in self._last_lines(each, line)
            if last in yields
        ]
        return max(found, default=None)

    @functools.cached_property
    def _marks(self) -> list[frozenset[int]]:
        """The nodes each input's own lines, forks and sides prove it passed, found once."""
        marks = []
        for each in self.inputs:
            # a step per input: the loop grows with the run's inputs
            if self.late():
                raise OutOfTimeError
            marks.append(self.flow.marked(each.lines, each.forks, self.nodes(each.sides)))
        return marks

    def _raised_out(self, each: Input, line: int) -> bool:
        """Whether the input's frame left the function by a raise its caller caught.

        The input did not fail, and the last line it ran toward the line goes on
        to the line with no condition between: only a raise out of the frame, or
        a yield it stayed at, kept it from the line.
        """
        yields = self.flow.yield_lines()
        return not each.failed and any(
            last not in yields and self.flow.straight(last, line)
            for last in self._last_lines(each, line)
        )

    def _last_lines(self, each: Input, line: int) -> list[int]:
        """The lines an input ran toward the line that no later line it ran came after.

        Asked once per input by ``left_at_yield`` and ``_raised_out``, so it
        checks the stop: the loop grows with the inputs.
        """
        if self.late():
            raise OutOfTimeError
        ran = each.lines & self.flow.reaching_lines(line)
        key = (ran, self.flow.run_of(line))
        if key not in self._lasts:
            self._lasts[key] = sorted(self.flow.last_among(ran))
        return self._lasts[key]
