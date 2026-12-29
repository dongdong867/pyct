"""The kernel timer of a process pyct owns: it sends a lost alarm again, and is off once done.

Python can take a SIGALRM and never run its handler for it. Each test runs in a child that owns
SIGALRM, as an input's own process does. The loss is made by a handler that skips one signal.
"""

import contextlib
import os
import signal
import time
from collections.abc import Callable

import pytest

from pyct.execution import deadline as deadline_module
from pyct.execution.deadline import DeadlineError, deadline
from pyct.run import child
from tests.unit.execution.ctrl_c_in_c import spin_until
from tests.unit.run.test_child import (
    ROOM,
    call_under,
    ctrl_c_as_the_way_out_begins,
    settled_then,
)

# what the kernel says of a real-time timer that is not running
OFF = (0.0, 0.0)


def timer() -> tuple[float, float]:
    return signal.getitimer(signal.ITIMER_REAL)


def lose_one_alarm(is_lost: Callable[[], bool]) -> list[bool]:
    """Skip the first alarm ``is_lost`` holds for, in this child. The list has an entry since."""
    handler = deadline_module._owned
    lost: list[bool] = []

    def skip_one(signal_number: int, frame: object) -> None:
        if not lost and is_lost():
            lost.append(True)
            return
        handler(signal_number, frame)  # pyrefly: ignore[bad-argument-type]

    # the next block finds another handler installed, and installs this one
    deadline_module._owned = skip_one
    return lost


def the_first() -> bool:
    return True


def the_one_after_a_hold() -> bool:
    return deadline_module._OWNER.hold.brief is not None


def hang_with_a_lost_alarm(is_lost: Callable[[], bool]) -> None:
    lost = lose_one_alarm(is_lost)
    started = time.monotonic()
    try:
        with deadline(started + 0.05):
            # a hang, bounded so the test fails rather than waits when no alarm comes
            spin_until(started + 30)
    except DeadlineError:
        took = time.monotonic() - started
        child._EXIT(0 if lost and took < 6 and timer() == OFF else 2)
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
@pytest.mark.parametrize("is_lost", [the_first, the_one_after_a_hold])
def test_the_deadline_still_ends_a_hang_when_one_alarm_is_lost(is_lost: Callable[[], bool]) -> None:
    assert settled_then(lambda: hang_with_a_lost_alarm(is_lost)) == 0


def catch_the_alarm() -> None:
    started = time.monotonic()
    with deadline(started + 0.05):
        with contextlib.suppress(DeadlineError):
            spin_until(started + 30)
        in_block = timer()
    child._EXIT(0 if in_block == OFF and time.monotonic() - started < 6 else 2)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_the_timer_is_off_once_the_target_caught_the_alarm() -> None:
    assert settled_then(catch_the_alarm) == 0


def under_the_block() -> None:
    os.kill(os.getpid(), signal.SIGALRM)
    for _ in range(1000):
        pass


def outside_the_block_s_frames() -> None:
    # a frame with a chain of its own, as a greenlet's is, handed to the handler by hand
    elsewhere = (number for number in ()).gi_frame  # pyrefly: ignore[missing-attribute]
    deadline_module._owned(signal.SIGALRM, elsewhere)


def early_alarm(land: Callable[[], None]) -> None:
    with deadline(time.monotonic() + 60):
        # an earlier block's signal, come late, into a block whose instant is far off
        land()
        in_block = timer()
    child._EXIT(0 if in_block != OFF and timer() == OFF else 2)


@pytest.mark.parametrize("land", [under_the_block, outside_the_block_s_frames])
def test_an_alarm_before_the_instant_leaves_the_timer_on_until_the_block_ends(
    land: Callable[[], None],
) -> None:
    assert settled_then(lambda: early_alarm(land)) == 0


def ctrl_c_as_the_timer_is_canceled() -> None:
    real = signal.setitimer

    def interrupt_the_cancel(
        which: int, seconds: float, interval: float = 0.0, /
    ) -> tuple[float, float]:
        if not seconds:
            raise KeyboardInterrupt
        return real(which, seconds, interval)

    signal.setitimer = interrupt_the_cancel
    try:
        call_under(deadline(time.monotonic() + ROOM))
    except KeyboardInterrupt:
        pass
    finally:
        signal.setitimer = real


def cut_short(way_out_cut: Callable[[], None]) -> None:
    way_out_cut()
    # bounded so the test fails rather than waits when the timer stays on
    until = time.monotonic() + ROOM + 10
    while timer() != OFF and time.monotonic() < until:
        pass
    child._EXIT(0 if timer() == OFF else 2)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
@pytest.mark.parametrize(
    "way_out_cut", [ctrl_c_as_the_way_out_begins, ctrl_c_as_the_timer_is_canceled]
)
def test_a_timer_a_ctrl_c_left_on_after_its_block_goes_off(way_out_cut: Callable[[], None]) -> None:
    assert settled_then(lambda: cut_short(way_out_cut)) == 0
