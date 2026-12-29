"""What an input reached, as its journal records hold it: the functions it entered and the sides
it took at their tests, read back by ``journal_reader``, the sides written by ``journal``.

A function is JSON ``[lines, branches]``, each branch ``[line, ways]``. A side is JSON
``[function, first_line, line, col, from_end, at_place, jumped]`` (``results.test_sides``).
"""

from __future__ import annotations

import json

from pyct.results.test_sides import JumpTest, Side


def side_payload(side: Side) -> bytes:
    test = side.test
    place = [test.function, test.first_line, test.line, test.col]
    return json.dumps([*place, test.from_end, test.at_place, side.jumped]).encode()


def side_read(value: object) -> Side:
    """A side taken at a test, from its record's JSON."""
    match value:
        case [str() as function, first_line, line, col, from_end, at_place, bool() as jumped]:
            numbers = (_number(each) for each in (first_line, line, col, from_end, at_place))
            return Side(JumpTest(function, *numbers), jumped)
    raise ValueError("a side is [function, first_line, line, col, from_end, at_place, jumped]")


def function_read(value: object) -> tuple[list[int], dict[int, frozenset[int]]]:
    """A function the call entered, from its record's JSON: its lines, and each branch line with
    the lines its ways lead to."""
    match value:
        case [list() as lines, list() as branches]:
            return [_number(line) for line in lines], dict(_branch(item) for item in branches)
    raise ValueError("an entered function is [lines, branches]")


def _branch(value: object) -> tuple[int, frozenset[int]]:
    """A branch as written: its line, and the lines its ways lead to."""
    match value:
        case [line, list() as leads] if leads:
            return _number(line), frozenset(_number(lead) for lead in leads)
    raise ValueError("a branch is [line, ways]")


def _number(value: object) -> int:
    """A whole number as written, such as a line. A bool is none."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError("a line, column or count is a whole number")
