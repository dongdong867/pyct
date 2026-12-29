"""The side an input took at a test, under a key the code as written and as pyct runs it share.

pyct runs the target from substituted code, while code compiled from the source holds other
instructions, so no offset names a test in both. A test is named by its function, its place and
its number among the tests at that place. The number counts from the last one: from Python 3.14
the source's code writes an `any` or `all` of a generator out in place, which puts more tests
before a statement's own.
"""

from __future__ import annotations

import dis
import types
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from pyct.results.blocks import TESTS


@dataclass(frozen=True)
class JumpTest:
    """A conditional jump or a loop's ``FOR_ITER``, by where it is in the source.

    ``function`` is the qualified name of the function that holds it and ``first_line`` that
    function's first line. ``from_end`` numbers it among the tests at its line and column, 0
    for the last one. ``at_place`` is how many tests the code that ran has there. It is no part
    of the key: it lets a reader of another compilation see whether the two hold as many, which
    they may not, as where a `finally` body is compiled twice.
    """

    function: str
    first_line: int
    line: int
    col: int
    from_end: int
    at_place: int = field(compare=False)


@dataclass(frozen=True)
class Side:
    """One way out of a test: whether it jumped, or fell through to the next instruction.

    Which of the two the value's truth gives is the compiler's choice, so no truth is kept.
    """

    test: JumpTest
    jumped: bool


class CodeSides:
    """The tests of one code object, and the side each BRANCH event at one of them took."""

    def __init__(self, code: types.CodeType, instructions: Iterable[dis.Instruction]) -> None:
        """``instructions`` is ``code``'s own, from ``dis``, which the caller has read."""
        places: defaultdict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for instruction in instructions:
            at = instruction.positions
            if instruction.opname not in TESTS or at is None:
                continue
            if at.lineno is not None and at.col_offset is not None:
                places[at.lineno, at.col_offset].append((instruction.offset, instruction.argval))
        self._tests: dict[int, tuple[JumpTest, int]] = {}
        for (line, col), tests in places.items():
            for from_end, (offset, jump) in enumerate(reversed(tests)):
                test = JumpTest(
                    code.co_qualname, code.co_firstlineno, line, col, from_end, len(tests)
                )
                self._tests[offset] = (test, jump)

    def test_at(self, offset: int) -> JumpTest | None:
        """The test at ``offset``, or None when none with a place in the source is there."""
        known = self._tests.get(offset)
        return None if known is None else known[0]

    def side(self, offset: int, target: int) -> Side | None:
        """The side a BRANCH event at ``offset`` that went to ``target`` took. None when no
        test with a place in the source is there, as at the end of an ``async for``."""
        known = self._tests.get(offset)
        if known is None:
            return None
        test, jump = known
        # every test jumps forward, and a `for` with no item left lands past its jump's target
        return Side(test, jumped=target >= jump)
