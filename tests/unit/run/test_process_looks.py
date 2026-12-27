"""pyct's process looks at an input's facts while it waits for the input's process to end."""

import itertools
import mmap
import signal
import time
from collections.abc import Callable

import pytest

from pyct.run import process
from pyct.run.journal import COMMITTED, HEAD, LINE, NUMBER, RECORDS, WORD
from pyct.run.journal_reader import JournalReader
from pyct.run.process import KILL_GRACE, LOOK_EVERY, Waited, watched
from tests.unit.run.test_process import sleeper


def _noting(looks: list[float]) -> Callable[[], bool]:
    """A look that notes when it ran, and never falls behind."""

    def look() -> bool:
        looks.append(time.monotonic())
        return False

    return look


def test_pyct_looks_while_the_process_runs() -> None:
    looks: list[float] = []
    started = time.monotonic()

    waited = watched(lambda: sleeper(1.0), None, _noting(looks))

    waited_for = time.monotonic() - started
    assert waited == Waited(signal=None, code=0, killed=False)
    # a look every 10 ms at most over the wait; a loaded machine makes fewer, never none
    assert 2 <= len(looks) <= waited_for / LOOK_EVERY + 1


def test_pyct_looks_until_it_kills_a_process_past_its_deadline() -> None:
    looks: list[float] = []
    started = time.monotonic()

    # three seconds, so a busy machine takes a look before the kill
    waited = watched(lambda: sleeper(60), started + 3, _noting(looks))

    assert waited == Waited(signal=signal.SIGKILL, code=None, killed=True)
    # looks stop at the kill, give or take how late a loaded machine wakes pyct's process
    assert looks
    assert looks[-1] < started + 3 + KILL_GRACE + 6


def test_pyct_looks_where_the_system_gives_no_notice_of_an_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process, "ends_by", lambda pid, instant: None)
    looks: list[float] = []

    waited = watched(lambda: sleeper(1.0), None, _noting(looks))

    assert waited == Waited(signal=None, code=0, killed=False)
    assert len(looks) >= 2


def test_a_look_that_raises_ends_the_process_on_the_way_out() -> None:
    def broken() -> bool:
        raise KeyboardInterrupt

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        watched(lambda: sleeper(60), None, broken)

    # the process was killed and reaped at once, not waited for
    assert time.monotonic() - started < 8


def _journal_of_lines(count: int) -> bytes:
    """``count`` committed line records, as a writer far ahead of pyct's looks leaves them."""
    records = (HEAD.pack(NUMBER.size, LINE) + NUMBER.pack(2)) * count
    header = bytearray(RECORDS)
    WORD.pack_into(header, COMMITTED * WORD.size, RECORDS + len(records))
    return bytes(header) + records


def test_the_kill_lands_between_two_looks_while_they_fall_behind() -> None:
    # about 24 MB of records, some 90 looks of 0.1 s or more each: over twice what the kill is due
    # in on any machine
    written = _journal_of_lines(1_500_000)
    with mmap.mmap(-1, len(written)) as buffer:
        # written before the process starts, so the first looks find them on a busy machine too
        buffer[:] = written
        reader = JournalReader(buffer)
        ends = [reader._at]

        def look() -> bool:
            behind = reader.look()
            time.sleep(0.1)
            ends.append(reader._at)
            return behind

        waited = watched(lambda: sleeper(60), time.monotonic() + 3, look)
        reader.finish()

    assert waited.killed
    # the kill waits for one look at most, a look reads a bounded stretch, and the kill left
    # records no look had read: a count of bytes, which a slow machine only makes smaller. A look
    # stops just past 256 KiB; written out, so a much longer look fails
    read = [later - earlier for earlier, later in itertools.pairwise(ends)]
    assert 0 < max(read) <= 300_000, max(read)
    assert ends[-1] < len(written)
