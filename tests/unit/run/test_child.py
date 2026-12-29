"""The input's own process, served for real in a child this test forks."""

import asyncio
import contextlib
import functools
import mmap
import os
import signal
import subprocess
import sys
import threading
import time
import types
import weakref
from collections.abc import Callable
from contextlib import AbstractContextManager

import pytest

from pyct.execution import deadline as deadline_module
from pyct.execution.deadline import _HOLD_AT_MOST as HOLD_AT_MOST
from pyct.execution.deadline import DeadlineError, deadline, own_the_alarm
from pyct.execution.execute import ExecutionContext, execute
from pyct.results.failure import FailureKind
from pyct.run import child
from pyct.run.child import serve, settle
from pyct.run.journal import CAPACITY, JournalWriter
from pyct.run.journal_reader import read
from pyct.run.process import STOP_SIGNALS
from tests.unit.execution.ctrl_c_in_c import (
    DEADLINE_IN,
    interrupted_call,
    spin_in_pyct,
    spin_until,
    ticks_until,
)

# how far off a deadline is where something must happen before it, on a busy machine too: one
# second was not always enough on a Mac at a load over 100
ROOM = 3.0


def test_a_raise_out_of_pyct_s_own_code_is_a_pyct_bug_on_the_input_s_line() -> None:
    def broken(watch: JournalWriter) -> None:
        raise RuntimeError("pyct broke")

    with mmap.mmap(-1, CAPACITY) as buffer:
        pid = os.fork()
        if pid == 0:
            serve(JournalWriter(buffer), broken)
        _, status = os.waitpid(pid, 0)
        reading = read(buffer)

    assert os.waitstatus_to_exitcode(status) == 0
    assert reading.ended
    assert reading.end is not None
    assert reading.end.kind is FailureKind.PYCT_BUG
    assert reading.end.detail == "RuntimeError: pyct broke"
    assert reading.end.traceback is not None
    assert "broken" in reading.end.traceback


def test_the_input_s_process_takes_each_stop_signal_by_its_default_action() -> None:
    previous = signal.signal(signal.SIGTERM, lambda number, frame: None)
    try:
        with mmap.mmap(-1, CAPACITY) as buffer:
            pid = os.fork()
            if pid == 0:
                settle(JournalWriter(buffer))
                defaults = all(signal.getsignal(n) is signal.SIG_DFL for n in STOP_SIGNALS)
                unblocked = not signal.pthread_sigmask(signal.SIG_BLOCK, set()) & STOP_SIGNALS
                os._exit(0 if defaults and unblocked else 1)
            _, status = os.waitpid(pid, 0)
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert os.waitstatus_to_exitcode(status) == 0


def settled_then(step: Callable[[], None]) -> int:
    """Fork a child that settles as an input's process, then runs ``step``: its exit code.

    The child exits 0 once the step is done, and 3 when a DeadlineError got out of it. It
    exits as the input's process does, so coverage.py saves what it measured there.
    """
    with mmap.mmap(-1, CAPACITY) as buffer:
        pid = os.fork()
        if pid == 0:
            settle(JournalWriter(buffer))
            try:
                step()
            except DeadlineError:
                child._EXIT(3)
            child._EXIT(0)
        _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def alarm_after_the_block() -> None:
    with deadline(time.monotonic() + 10):
        pass
    # the kernel timer's SIGALRM, come late, after its block has ended
    os.kill(os.getpid(), signal.SIGALRM)
    for _ in range(1000):
        pass


def test_a_late_alarm_in_the_input_s_process_neither_ends_it_nor_raises() -> None:
    assert settled_then(alarm_after_the_block) == 0


def hang_until_the_deadline() -> None:
    try:
        with deadline(time.monotonic() + 0.05):
            while True:
                pass
    except DeadlineError:
        return
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_the_input_s_own_alarm_still_ends_a_hang() -> None:
    assert settled_then(hang_until_the_deadline) == 0


def after_the_c_call() -> int:
    """The target's Python after its C call: a call, where Python handles a waiting signal."""
    return 1


def c_call_past_the_deadline_then_python() -> None:
    started = time.monotonic()
    try:
        with deadline(started + 0.02):
            # one C call that checks for no signal and returns past the deadline
            sum(range(30_000_000))
            after_the_c_call()
    except DeadlineError:
        return
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_a_c_call_that_returns_past_its_deadline_still_ends_as_a_timeout() -> None:
    # the alarm, held briefly where it lands, is still owed when the block ends
    assert settled_then(c_call_past_the_deadline_then_python) == 0


def c_call_past_the_deadline_then_a_caught_alarm() -> None:
    # no alarm waits where no stop shows until the suppress has begun, however busy the machine
    deadline_module._BRIEF_HOLD = 0.5
    at = time.monotonic() + ROOM
    with deadline(at):
        sum(ticks_until(at + 1))
        # the alarm, held briefly here, raises once its hold is over, and the target catches it
        with contextlib.suppress(DeadlineError):
            spin_until(time.monotonic() + 30)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_alarm_that_raised_owes_nothing_once_the_target_caught_it() -> None:
    # the block ends as the target ended it, as when the alarm raises where it lands
    assert settled_then(c_call_past_the_deadline_then_a_caught_alarm) == 0


def c_callable_target_past_the_deadline() -> None:
    # a target that is itself one C call, which returns past the deadline straight into pyct, whose
    # frames end the block inside the brief hold, however busy the machine
    deadline_module._BRIEF_HOLD = 0.5
    at = time.monotonic() + ROOM
    ctx = ExecutionContext(fn=functools.partial(sum, ticks_until(at + 1)), file=__file__)
    result = execute(ctx, {}, at)
    child._EXIT(0 if result.failure is None else 2)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_a_c_callable_target_that_returns_past_its_deadline_keeps_its_own_ending() -> None:
    # the alarm lands first in pyct's own frames, held there, so it owes nothing
    assert settled_then(c_callable_target_past_the_deadline) == 0


def test_the_input_s_deadline_starts_no_thread() -> None:
    def count_threads() -> None:
        with deadline(time.monotonic() + 10):
            running = threading.active_count()
        child._EXIT(0 if running == 1 else 1)

    assert settled_then(count_threads) == 0


def hang_after_an_import_takes_sigalrm() -> None:
    # the target's import installs a SIGALRM handler of its own
    signal.signal(signal.SIGALRM, lambda number, frame: None)
    running = 0
    try:
        with deadline(time.monotonic() + ROOM):
            running = threading.active_count()
            while True:
                pass
    except DeadlineError:
        child._EXIT(0 if running == 1 else 2)
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_the_input_s_process_keeps_the_alarm_its_target_s_import_took() -> None:
    assert settled_then(hang_after_an_import_takes_sigalrm) == 0


def late_alarm_into_the_next_block() -> None:
    with deadline(time.monotonic() + 10):
        pass
    with deadline(time.monotonic() + 10):
        # the first block's timer, come late, into a block whose instant is far off
        os.kill(os.getpid(), signal.SIGALRM)
        for _ in range(1000):
            pass


def test_a_late_alarm_in_a_process_pyct_owns_leaves_the_next_block_running() -> None:
    assert settled_then(late_alarm_into_the_next_block) == 0


def call_under(guard: AbstractContextManager[None]) -> None:
    """A call under a deadline, held by a frame of its own, as pyct's call of the target is."""
    with guard:
        time.sleep(0.001)


def spin_past(at: float) -> None:
    """Run past the deadline ``at`` outside any block, where pyct's own clean-up would run."""
    while time.monotonic() < at + 0.2:
        pass


def ctrl_c_as_the_timer_is_armed() -> None:
    real = signal.setitimer

    def arm_then_interrupt(
        which: int, seconds: float, interval: float = 0.0, /
    ) -> tuple[float, float]:
        armed = real(which, seconds, interval)
        if seconds:
            # a Ctrl-C Python handles as setitimer returns
            raise KeyboardInterrupt
        return armed

    signal.setitimer = arm_then_interrupt
    at = time.monotonic() + ROOM
    try:
        call_under(deadline(at))
    except KeyboardInterrupt:
        pass
    finally:
        signal.setitimer = real
    spin_past(at)


def ctrl_c_as_the_way_out_begins() -> None:
    at = time.monotonic() + ROOM
    guard = deadline(at)
    way_out = type(guard).__exit__.__code__

    def interrupt(frame: types.FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is way_out:
            raise KeyboardInterrupt

    sys.settrace(interrupt)
    try:
        call_under(guard)
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(None)
    spin_past(at)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
@pytest.mark.parametrize("step", [ctrl_c_as_the_timer_is_armed, ctrl_c_as_the_way_out_begins])
def test_a_ctrl_c_at_a_block_s_edge_leaves_no_alarm_to_raise_after_it(
    step: Callable[[], None],
) -> None:
    assert settled_then(step) == 0


def alarm_on_a_ctrl_c_in_flight() -> None:
    hold_long()
    at = time.monotonic() + ROOM
    try:
        with deadline(at):
            try:
                raise KeyboardInterrupt
            except KeyboardInterrupt:
                # the alarm lands while the Ctrl-C is on its way out of the target
                spin_until(at + 0.1)
                raise
    except KeyboardInterrupt:
        return


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_owned_alarm_that_lands_on_a_ctrl_c_leaves_it_to_go_on() -> None:
    assert settled_then(alarm_on_a_ctrl_c_in_flight) == 0


def hang_after_a_cancel_spans_the_deadline() -> None:
    started = time.monotonic()
    try:
        with deadline(started + 0.05):
            try:
                raise asyncio.CancelledError
            except asyncio.CancelledError:
                # the alarm lands while the target handles its own cancel, then it hangs
                spin_until(time.monotonic() + 0.1)
            # a hang, bounded so the test fails rather than waits when no alarm comes
            spin_until(time.monotonic() + 30)
    except DeadlineError:
        # a block that ends by itself with its alarm still owed raises too, 30 s on
        child._EXIT(0 if time.monotonic() - started < 6 else 2)
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_owned_alarm_that_lands_on_a_target_s_own_base_exception_still_stops_it() -> None:
    assert settled_then(hang_after_a_cancel_spans_the_deadline) == 0


def hang_after_catching_a_ctrl_c_that_spans_the_deadline() -> None:
    started = time.monotonic()
    try:
        with deadline(started + 0.05):
            try:
                raise KeyboardInterrupt
            except KeyboardInterrupt:
                spin_until(time.monotonic() + 0.1)
            # the stop is done with, so the alarm it held back comes now. A hang, bounded so the
            # test fails rather than waits when no alarm comes
            spin_until(time.monotonic() + 30)
    except DeadlineError:
        child._EXIT(0 if time.monotonic() - started < 6 else 2)
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_owned_alarm_held_back_by_a_ctrl_c_comes_once_it_is_caught() -> None:
    assert settled_then(hang_after_catching_a_ctrl_c_that_spans_the_deadline) == 0


def hold_a_ctrl_c_past_the_bound() -> None:
    at = time.monotonic() + ROOM
    try:
        with deadline(at):
            try:
                raise KeyboardInterrupt
            except KeyboardInterrupt:
                # a handler that never returns, bounded so the test fails rather than waits
                spin_until(at + 30)
    except DeadlineError:
        late = time.monotonic() - at
        # the hold is half a second from when the alarm first lands, a moment before or after its
        # instant; written out, so a much longer hold fails
        child._EXIT(0 if 0.45 <= late < 6.5 else 2)
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_owned_alarm_held_back_by_a_ctrl_c_that_never_leaves_comes_after_a_bound() -> None:
    assert settled_then(hold_a_ctrl_c_past_the_bound) == 0


def owned_ctrl_c_during_a_c_call(name: str) -> None:
    # a process pyct owns, as the command line's, where a Ctrl-C raises as it does anywhere
    own_the_alarm()
    started = time.monotonic()
    try:
        interrupted_call(name)
    except KeyboardInterrupt:
        # the call returned after the hold would have run out, counted from the deadline
        returned = time.monotonic() - started
        child._EXIT(0 if returned > DEADLINE_IN + HOLD_AT_MOST + 0.1 else 2)
    child._EXIT(3)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
@pytest.mark.parametrize("name", ["total", "total_then_finally"])
def test_an_owned_ctrl_c_during_a_c_call_that_outlives_the_deadline_reaches_the_caller(
    name: str,
) -> None:
    pid = os.fork()
    if pid == 0:
        owned_ctrl_c_during_a_c_call(name)
    _, status = os.waitpid(pid, 0)

    assert os.waitstatus_to_exitcode(status) == 0


def hold_long() -> None:
    """Have an alarm a Ctrl-C holds back wait a minute in this child, not half a second, so one
    that comes within seconds was not held for it."""
    deadline_module._HOLD_AT_MOST = 60.0


def hang_in_pyct_s_own_frames() -> None:
    hold_long()
    spin = spin_in_pyct()
    started = time.monotonic()
    try:
        with deadline(started + 0.05):
            spin(started + 30)
    except DeadlineError:
        child._EXIT(0 if time.monotonic() - started < 6 else 2)
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_owned_hang_in_pyct_s_own_frames_ends_near_its_deadline() -> None:
    assert settled_then(hang_in_pyct_s_own_frames) == 0


def ctrl_c_after_an_alarm_held_in_pyct_s_frames() -> None:
    own_the_alarm()
    # the C call begins inside the brief hold, however busy the machine, and outlives it
    deadline_module._BRIEF_HOLD = 0.5
    spin = spin_in_pyct()
    subprocess.Popen(["sh", "-c", f"sleep {ROOM + 0.2}; kill -INT {os.getpid()}"])
    at = time.monotonic() + ROOM
    try:
        with deadline(at):
            # pyct's own work as the deadline comes, until the alarm is held there once, then
            # one long C call a Ctrl-C lands in
            spin(at + 1, deadline_module._OWNER)
            sum(ticks_until(at + 4))
    except KeyboardInterrupt:
        child._EXIT(0)
    except DeadlineError:
        # caught here, so it does not run the rest of the suite in this child
        child._EXIT(4)
    child._EXIT(3)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_owned_ctrl_c_after_an_alarm_held_in_pyct_s_frames_reaches_the_caller() -> None:
    pid = os.fork()
    if pid == 0:
        ctrl_c_after_an_alarm_held_in_pyct_s_frames()
    _, status = os.waitpid(pid, 0)

    assert os.waitstatus_to_exitcode(status) == 0


def hang_while_the_caller_handles_a_ctrl_c() -> None:
    hold_long()
    started = time.monotonic()
    try:
        raise KeyboardInterrupt
    except KeyboardInterrupt:
        try:
            with deadline(started + 0.05):
                spin_until(started + 30)
        except DeadlineError:
            child._EXIT(0 if time.monotonic() - started < 6 else 2)
    child._EXIT(1)


@pytest.mark.usefixtures("deadline_fires_in_a_child")
def test_an_owned_ctrl_c_handled_before_the_block_holds_no_alarm_back() -> None:
    assert settled_then(hang_while_the_caller_handles_a_ctrl_c) == 0


class Held:
    """An object only a handled exception's frame keeps alive."""


def raise_holding(held: Held) -> None:
    raise ValueError(type(held).__name__)


def block_inside_a_handled_exception() -> None:
    held = Held()
    freed = weakref.ref(held)
    try:
        raise_holding(held)
    except ValueError:
        del held
        with deadline(time.monotonic() + 10):
            pass
    # the handler has ended, so nothing holds its exception, its frames or their locals
    child._EXIT(0 if freed() is None else 2)


def test_an_owned_block_keeps_no_exception_handled_as_it_began_once_it_ends() -> None:
    assert settled_then(block_inside_a_handled_exception) == 0
