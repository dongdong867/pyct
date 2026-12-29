"""How pyct reads the end of an input's process: the rules, the raw status, the reaping."""

import contextlib
import dataclasses
import functools
import os
import signal
import threading
import time
from collections.abc import Callable, Generator

import pytest

from pyct.core.foundation.branch import Branch, Site
from pyct.results.failure import Failure, FailureKind
from pyct.results.record import DowngradeCount
from pyct.run import process
from pyct.run.journal_reader import Reading
from pyct.run.process import (
    KILL_GRACE,
    Child,
    Stopped,
    Waited,
    ending,
    refuse_after_a_stop,
    stop,
    stop_asked,
    watched,
)
from tests.unit.another_thread import another_thread

SITE = Site(file="t.py", line=3, col=7)

FORK = Branch(expression=["<", "x", 10], taken=True, site=Site(file="t.py", line=2, col=7))
RAISED = Failure(kind=FailureKind.TARGET_RAISED, detail="ValueError: x")
FACTS = Reading(
    lines=frozenset({2, 3}),
    branches=(FORK,),
    downgrades=(DowngradeCount(name="__abs__", count=2, site=SITE),),
    started=True,
)
NOT_ENDED = FACTS
ENDED = dataclasses.replace(FACTS, ended=True, end=RAISED)
RETURNED = dataclasses.replace(FACTS, ended=True, end=None)
INCOMPLETE = dataclasses.replace(FACTS, problem="could not keep a fork the input took")
BOUNDED = dataclasses.replace(FACTS, bound="the journal is full at 4096 bytes")
NOT_STARTED = dataclasses.replace(FACTS, started=False)
EXITED = Waited(signal=None, code=0)
SEGFAULTED = Waited(signal=signal.SIGSEGV, code=None)
KILLED = Waited(signal=signal.SIGKILL, code=None, killed=True)


@pytest.mark.parametrize(
    ("reading", "waited", "failure"),
    [
        pytest.param(
            INCOMPLETE,
            EXITED,
            Failure(kind=FailureKind.PYCT_BUG, detail="could not keep a fork the input took"),
            id="incomplete-facts-beat-everything",
        ),
        pytest.param(
            BOUNDED,
            KILLED,
            Failure(kind=FailureKind.TOO_LONG, detail="the journal is full at 4096 bytes"),
            id="the-input-s-bound-beats-a-kill",
        ),
        pytest.param(
            dataclasses.replace(
                BOUNDED, ended=True, end=Failure(kind=FailureKind.PYCT_BUG, detail="boom")
            ),
            EXITED,
            Failure(kind=FailureKind.PYCT_BUG, detail="boom"),
            id="a-pyct-bug-ending-beats-the-bound",
        ),
        pytest.param(
            dataclasses.replace(BOUNDED, ended=True, end=RAISED),
            EXITED,
            Failure(kind=FailureKind.TOO_LONG, detail="the journal is full at 4096 bytes"),
            id="the-bound-beats-the-target-s-own-ending",
        ),
        pytest.param(
            dataclasses.replace(BOUNDED, problem="could not read the input's facts at byte 8"),
            EXITED,
            Failure(kind=FailureKind.PYCT_BUG, detail="could not read the input's facts at byte 8"),
            id="a-problem-beats-the-bound",
        ),
        pytest.param(ENDED, KILLED, RAISED, id="the-calls-own-ending-beats-a-late-kill"),
        pytest.param(RETURNED, SEGFAULTED, None, id="a-call-that-returned-returned"),
        pytest.param(
            NOT_ENDED,
            KILLED,
            Failure(kind=FailureKind.TIMEOUT, detail="deadline passed"),
            id="killed-by-pyct",
        ),
        pytest.param(
            NOT_ENDED,
            SEGFAULTED,
            Failure(kind=FailureKind.CRASHED, detail="killed by SIGSEGV"),
            id="killed-by-a-signal",
        ),
        pytest.param(
            NOT_ENDED,
            Waited(signal=99, code=None),
            Failure(kind=FailureKind.CRASHED, detail="killed by signal 99"),
            id="a-signal-python-names-no-name",
        ),
        pytest.param(
            NOT_ENDED,
            Waited(signal=None, code=3),
            Failure(kind=FailureKind.SYSTEM_EXIT, detail="exited with code 3"),
            id="exited",
        ),
        pytest.param(
            NOT_STARTED,
            Waited(signal=None, code=1),
            Failure(
                kind=FailureKind.PYCT_BUG,
                detail="the input's process ended before its call began: exited with code 1",
            ),
            id="exited-before-the-call-began",
        ),
        pytest.param(
            NOT_STARTED,
            SEGFAULTED,
            Failure(
                kind=FailureKind.PYCT_BUG,
                detail="the input's process ended before its call began: killed by SIGSEGV",
            ),
            id="killed-before-the-call-began",
        ),
        pytest.param(
            NOT_STARTED,
            KILLED,
            Failure(kind=FailureKind.TIMEOUT, detail="deadline passed"),
            id="killed-by-pyct-before-the-call-began",
        ),
    ],
)
def test_the_first_rule_that_holds_says_how_the_input_ended(
    reading: Reading, waited: Waited, failure: Failure | None
) -> None:
    result = ending(reading, waited)

    assert result.failure == failure
    # the facts the process wrote stay, however it ended
    assert result.lines == FACTS.lines
    assert result.branches == FACTS.branches
    assert result.downgrades == FACTS.downgrades


def test_a_status_says_the_exit_code_or_the_signal() -> None:
    exited = os.fork()
    if exited == 0:
        os._exit(3)
    signaled = os.fork()
    if signaled == 0:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(10)
        os._exit(0)

    assert Waited.of(os.waitpid(exited, 0)[1]) == Waited(signal=None, code=3)
    assert Waited.of(os.waitpid(signaled, 0)[1]) == Waited(signal=signal.SIGTERM, code=None)


def test_ending_a_process_that_still_runs_kills_and_reaps_it() -> None:
    pid = os.fork()
    if pid == 0:
        time.sleep(10)
        os._exit(0)
    child = Child(pid)

    child.end()

    assert child.status is not None
    assert Waited.of(child.status).signal == signal.SIGKILL
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def test_ending_a_process_already_reaped_leaves_its_pid_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    killed: list[int] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append(pid))
    child = Child(pid)

    # reaped by pyct, the status lost on the way out: the pid may be another process's now
    child.end()

    assert killed == []


def sleeper(seconds: float) -> int:
    """A child that sleeps, then exits 0: the pid, for ``watched`` to wait on."""
    pid = os.fork()
    if pid == 0:
        time.sleep(seconds)
        os._exit(0)
    return pid


def test_a_process_past_the_deadline_is_killed_after_the_grace() -> None:
    started = time.monotonic()

    waited = watched(lambda: sleeper(60), started + 0.1)

    took = time.monotonic() - started
    assert waited == Waited(signal=signal.SIGKILL, code=None, killed=True)
    assert 0.1 + KILL_GRACE <= took < 0.1 + KILL_GRACE + 6


def test_a_process_that_ends_before_the_deadline_is_left_to_end() -> None:
    waited = watched(lambda: sleeper(0), time.monotonic() + 30)

    assert waited == Waited(signal=None, code=0, killed=False)
    # pyct's process armed no timer for the kill
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_with_no_deadline_pyct_waits_as_long_as_the_process_runs() -> None:
    waited = watched(lambda: sleeper(0.2), None)

    assert waited == Waited(signal=None, code=0, killed=False)


def test_a_ctrl_c_as_the_process_starts_still_ends_it() -> None:
    started: list[int] = []
    began = time.monotonic()

    def start_then_interrupt() -> int:
        pid = sleeper(30)
        started.append(pid)
        # a Ctrl-C landing after the process exists, before pyct holds its pid. Aimed at this
        # thread, the one pyct waits in, as the only thread of a process pyct forks from
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)
        return pid

    with pytest.raises(KeyboardInterrupt):
        watched(start_then_interrupt, None)

    # killed, not waited for: the process would sleep 30 s
    assert time.monotonic() - began < 10
    # the process was killed and reaped on the way out, so no pid of it is left to wait for
    with pytest.raises(ChildProcessError):
        os.waitpid(started[0], os.WNOHANG)


def says_it_runs(running: int, started: list[int]) -> int:
    """A child that writes to ``running`` once it runs, then sleeps; its pid goes in ``started``."""
    pid = os.fork()
    if pid == 0:
        os.write(running, b"!")
        time.sleep(30)
        os._exit(0)
    started.append(pid)
    return pid


def interrupt_once_it_runs(ready: int, waiting: int) -> None:
    """SIGINT the thread ``waiting`` once the child says on ``ready`` that it runs."""
    os.read(ready, 1)
    signal.pthread_kill(waiting, signal.SIGINT)


@contextlib.contextmanager
def interrupted_once_running(started: list[int]) -> Generator[Callable[[], int]]:
    """A start for ``watched`` whose process, once it runs, gets pyct's waiting thread a SIGINT.

    Only pyct's process is interrupted, in the thread that waits, as by a
    kill aimed at pyct alone.
    """
    ready, running = os.pipe()
    waiting = threading.get_ident()
    interrupter = threading.Thread(target=interrupt_once_it_runs, args=(ready, waiting))
    interrupter.start()
    try:
        yield functools.partial(says_it_runs, running, started)
    finally:
        interrupter.join()
        os.close(ready)
        os.close(running)


def test_a_ctrl_c_while_pyct_waits_ends_the_process_and_goes_on() -> None:
    started: list[int] = []
    began = time.monotonic()

    with interrupted_once_running(started) as start, pytest.raises(KeyboardInterrupt):
        watched(start, None)

    # killed, not waited for: the process would sleep 30 s
    assert time.monotonic() - began < 10
    with pytest.raises(ChildProcessError):
        os.waitpid(started[0], os.WNOHANG)


# a pid no real process of this test holds: the system calls on it are the fake's
FAKE_PID = 999_999


class Exited:
    """A process that has exited with ``code`` and waits to be reaped, as the system reports it.

    It answers os.waitpid and os.kill in its place. No real process gives
    this state on demand: the system can report a child ended before it lets
    a wait reap it, so a test waiting for that state races the system.
    """

    def __init__(self, code: int) -> None:
        # a raw status as waitpid gives it: the exit code above the low byte
        self.status = code << 8
        self.reaped = False
        self.killed: list[int] = []

    def waitpid(self, pid: int, options: int) -> tuple[int, int]:
        if self.reaped:
            raise ChildProcessError(10, "No child processes")
        self.reaped = True
        return pid, self.status

    def kill(self, pid: int, sig: int) -> None:
        self.killed.append(sig)


def exited(monkeypatch: pytest.MonkeyPatch) -> Exited:
    """A process that exited with code 4, not yet reaped, standing in for the system."""
    process = Exited(4)
    monkeypatch.setattr(os, "waitpid", process.waitpid)
    monkeypatch.setattr(os, "kill", process.kill)
    return process


def reaped() -> int:
    """The pid of a real child that exited and was reaped already."""
    pid = os.fork()
    if pid == 0:
        os._exit(4)
    os.waitpid(pid, 0)
    return pid


def test_a_process_the_kill_found_ended_is_read_from_what_it_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = exited(monkeypatch)
    child = Child(FAKE_PID)

    # the kill comes after the process ended and before the wait reaped it
    child.kill_if_running()
    waited = child.wait()

    assert waited == Waited(signal=None, code=4, killed=False)
    assert process.killed == []


def test_the_kill_leaves_a_process_it_already_read_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = exited(monkeypatch)
    child = Child(FAKE_PID)
    child.kill_if_running()

    child.kill_if_running()

    assert process.killed == []


def test_the_kill_leaves_a_process_the_wait_reaped_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = reaped()
    killed: list[int] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append(pid))

    # the wait reaped it before the status was kept, and the kill comes after
    Child(pid).kill_if_running()

    assert killed == []


def test_a_wait_on_a_process_no_one_kept_the_status_of_raises() -> None:
    pid = reaped()

    with pytest.raises(ChildProcessError):
        Child(pid).wait()


def test_ending_a_process_that_exited_reaps_it_without_a_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = exited(monkeypatch)
    child = Child(FAKE_PID)

    child.end()

    assert process.killed == []
    assert child.status is not None
    assert Waited.of(child.status) == Waited(signal=None, code=4)


def test_a_second_ctrl_c_as_pyct_ends_the_process_still_reaps_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = sleeper(10)
    real_kill = os.kill

    def kill_then_interrupt(target: int, sig: int) -> None:
        real_kill(target, sig)
        # a second Ctrl-C, landing between the kill and the reap
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)

    monkeypatch.setattr(os, "kill", kill_then_interrupt)

    with pytest.raises(KeyboardInterrupt):
        Child(pid).end()

    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def left_unreaped(pid: int) -> bool:
    """Whether ``pid`` was left unreaped, running or dead; one left so is killed and reaped here."""
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    if done == 0:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    return True


def test_a_ctrl_c_as_the_process_starts_ends_it_while_another_thread_runs() -> None:
    started: list[int] = []
    began = time.monotonic()

    def start_then_interrupt() -> int:
        pid = sleeper(30)
        started.append(pid)
        # aimed at the whole process: with SIGINT held in this thread, the other thread takes it,
        # while this one is still starting the process
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)
        return pid

    with another_thread(), pytest.raises(KeyboardInterrupt):
        watched(start_then_interrupt, None)

    # killed, not waited for: the process would sleep 30 s
    assert time.monotonic() - began < 10
    assert not left_unreaped(started[0])


def test_a_second_ctrl_c_as_pyct_ends_the_process_reaps_it_while_another_thread_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = sleeper(10)
    real_kill = os.kill

    def kill_then_interrupt(target: int, sig: int) -> None:
        real_kill(target, sig)
        # aimed at the whole process, landing on the other thread before the reap
        real_kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)

    monkeypatch.setattr(os, "kill", kill_then_interrupt)

    with another_thread(), pytest.raises(KeyboardInterrupt):
        Child(pid).end()

    monkeypatch.undo()
    assert not left_unreaped(pid)


def test_a_stop_raises_and_refuses_every_input_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(process, "_stop_asked", False)
    refuse_after_a_stop()

    with pytest.raises(Stopped):
        stop()

    assert stop_asked()
    with pytest.raises(Stopped):
        refuse_after_a_stop()
