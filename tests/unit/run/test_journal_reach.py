"""What an input reached beyond its lines crosses the journal: the functions it entered, with
their lines and branches, and each way a branch went."""

import json

from pyct.results.coverage import Reach
from pyct.results.test_sides import JumpTest, Side
from pyct.run.journal import ENTERED, SIDE, WENT, JournalWriter
from pyct.run.journal_reader import read
from pyct.run.process import Waited, ending


def test_each_function_entered_and_each_way_reads_back_as_written() -> None:
    buffer = bytearray(1 << 16)
    writer = JournalWriter(buffer)

    writer.line(2)
    writer.entered(frozenset({1, 2, 3, 4}), {2: frozenset({3, 4})})
    writer.went(2, 4)
    writer.entered(frozenset({7, 8}), {})
    writer.went(2, 3)

    reading = read(buffer)
    assert reading.lines == {2}
    assert reading.reach == Reach(
        function_lines=frozenset({1, 2, 3, 4, 7, 8}),
        branches={2: frozenset({3, 4})},
        went=frozenset({(2, 4), (2, 3)}),
    )


def test_each_side_reads_back_as_written_with_no_ending_written() -> None:
    buffer = bytearray(1 << 16)
    writer = JournalWriter(buffer)
    inner = JumpTest("Cart.total.<locals>.<genexpr>", 3, 4, 8, from_end=1, at_place=2)

    writer.start()
    writer.side(Side(inner, jumped=True))
    writer.side(Side(inner, jumped=False))

    reading = read(buffer)
    assert not reading.ended
    assert reading.reach.sides == {Side(inner, jumped=True), Side(inner, jumped=False)}
    assert {side.test.at_place for side in reading.reach.sides} == {2}


def test_an_untouched_journal_reached_nothing() -> None:
    assert read(bytearray(1 << 16)).reach == Reach()


def test_an_input_s_result_carries_what_its_journal_reached() -> None:
    buffer = bytearray(1 << 16)
    writer = JournalWriter(buffer)
    writer.start()
    writer.entered(frozenset({1, 2}), {})
    writer.went(1, 2)
    writer.end(None)

    result = ending(read(buffer), Waited.of(0))

    assert result.reach == Reach(function_lines=frozenset({1, 2}), went=frozenset({(1, 2)}))


def test_a_reach_record_of_the_wrong_shape_stops_the_reading() -> None:
    for kind, payload in (
        # a branch line with no lines its ways lead to
        (ENTERED, json.dumps([[1, 2], [[2]]]).encode()),
        # lines that are no list, and a line that is a bool
        (ENTERED, json.dumps([1, []]).encode()),
        (ENTERED, json.dumps([[True], []]).encode()),
        # a way with one line
        (WENT, b"\x01" * 8),
        # a side with no number, and one whose way is no bool
        (SIDE, json.dumps(["f", 1, 2, 4, 1, True]).encode()),
        (SIDE, json.dumps(["f", 1, 2, 4, 0, 1, 1]).encode()),
    ):
        buffer = bytearray(1 << 16)
        JournalWriter(buffer)._record(kind, payload)

        assert read(buffer).problem is not None, kind
