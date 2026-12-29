"""How each input ended on its way to a line no input ran, read from its lines and forks."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, field

from pyct.results.graphs import OutOfTimeError
from pyct.results.way import Flow, Fork, Place


@dataclass(frozen=True)
class Input:
    """One input as a file's flow reads it: its lines, its forks there, and how it ended."""

    lines: frozenset[int]
    forks: tuple[Fork, ...]
    failed: bool


@dataclass(frozen=True)
class Ending:
    """An input that went as far toward a line as any did, and how it ended before it.

    ``stopped`` says it failed, or left the frame by a raise its caller caught.
    ``caught`` holds the raise nodes it entered from a block the line can still
    be reached from, such as a raise the function caught and went on from.
    """

    marked: frozenset[int]
    stopped: bool
    caught: frozenset[int]

    @property
    def ended(self) -> bool:
        return self.stopped or bool(self.caught)


@dataclass
class Endings:
    """One function's inputs, read for how each ended before a line.

    ``passed`` holds the nodes the run proves some input passed, and ``late``
    says the analysis's stop has come.
    """

    flow: Flow
    inputs: tuple[Input, ...]
    passed: frozenset[int]
    late: Callable[[], bool]
    _lasts: dict[tuple[frozenset[int], tuple[int, ...]], list[int]] = field(default_factory=dict)
    # `Flow.passed_before` of each set of caught raises asked about: inputs and lines share them
    _pasts: dict[frozenset[int], frozenset[int]] = field(default_factory=dict)

    def before(self, line: int) -> tuple[Ending, ...]:
        """How each input that went as far toward ``line`` as any did ended, alike ones once."""
        frontier = self.flow.deepest(line, self.passed)
        away = self.flow.raises_toward(line)
        inputs = zip(self.flow.pace.each(self.inputs), self._marks, strict=True)
        return tuple(
            dict.fromkeys(
                Ending(marked, each.failed or self._raised_out(each, line), marked & away)
                for each, marked in inputs
                if frontier is None or frontier in marked
            )
        )

    def any_went_past(self, side: Place, endings: tuple[Ending, ...]) -> bool:
        """Whether an input reached the side's test and did not end past it: it did not stop,
        and caught no raise it could have entered after the test. Which side it took is not asked.

        An input that caught such a raise is not counted, even when the raise came before
        the test, as in one input with a bad row and then a good one in a loop: line coverage
        cannot tell the order.
        """
        return any(
            side.source in each.marked
            and not each.stopped
            and side.source not in self._past(each.caught)
            for each in self.flow.pace.each(endings)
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

    def _past(self, caught: frozenset[int]) -> frozenset[int]:
        if caught not in self._pasts:
            self._pasts[caught] = self.flow.passed_before(caught)
        return self._pasts[caught]

    @functools.cached_property
    def _marks(self) -> list[frozenset[int]]:
        """The nodes each input's own lines and forks prove it passed, found once."""
        marks = []
        for each in self.inputs:
            # a step per input: the loop grows with the run's inputs
            if self.late():
                raise OutOfTimeError
            marks.append(self.flow.marked(each.lines, each.forks))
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
