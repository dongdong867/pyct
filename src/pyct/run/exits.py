"""The system's notice that a process pyct started has ended, waited for up to an instant.

kqueue tells of it where the system has kqueue, macOS and the BSDs, and a
pidfd elsewhere, Linux 5.3 or later. A system that has neither, or refuses
the call, as an older kernel or a container's syscall filter does, gives no
notice, and the caller asks the process itself instead. So does Linux before
6.16 when it answers EINVAL, as it can for a process that is gone while its
number is still held, as by a group it led. Nothing here reaps
the process, so its pid stays its own until the caller reaps it, or the system does, as Linux does
with SIGCHLD ignored.
"""

from __future__ import annotations

import errno
import math
import os
import select
import time

# the longest single wait: poll takes milliseconds as a C int, so a budget of weeks waits in steps
LONGEST_WAIT = 86_400.0

# what pidfd_open says when it gives no notice: ENOSYS without pidfds, EPERM when they are
# forbidden, and EINVAL, before Linux 6.16, for some processes that are gone
_NO_NOTICE = frozenset({errno.ENOSYS, errno.EPERM, errno.EINVAL})


def ends_by(pid: int, instant: float) -> bool | None:
    """Whether ``pid``, a process pyct started and has not reaped, ends by monotonic ``instant``.

    None when the system gives no notice.
    """
    while True:
        left = max(instant - time.monotonic(), 0.0)
        step = min(left, LONGEST_WAIT)
        noticed = _kqueue_says(pid, step) if hasattr(select, "kqueue") else _pidfd_says(pid, step)
        if noticed is not False or step == left:
            return noticed


def _kqueue_says(pid: int, left: float) -> bool:
    """Whether kqueue tells of the process's exit within ``left`` seconds."""
    queue = select.kqueue()
    try:
        exit_note = select.kevent(
            pid,
            filter=select.KQ_FILTER_PROC,
            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
            fflags=select.KQ_NOTE_EXIT,
        )
        events = queue.control([exit_note], 1, left)
    finally:
        queue.close()
    for event in events:
        # a process that already ended cannot be watched, and says so as ESRCH
        if event.flags & select.KQ_EV_ERROR and event.data != errno.ESRCH:
            raise OSError(event.data, os.strerror(event.data))
    return bool(events)


def _pidfd_says(pid: int, left: float) -> bool | None:
    """Whether the process's pidfd reads as ready, as it does once the process ended, in time.

    A process that pidfd_open says is not there (ESRCH) counts as ended. None when the system has
    no pidfd, refuses one, or answers EINVAL, which does not say the process ended.
    """
    try:
        notice = os.pidfd_open(pid)  # pyrefly: ignore[missing-attribute]
    except AttributeError:
        return None
    except ProcessLookupError:
        return True
    except OSError as error:
        if error.errno in _NO_NOTICE:
            return None
        raise
    try:
        poller = select.poll()
        poller.register(notice, select.POLLIN)
        return bool(poller.poll(math.ceil(left * 1000)))
    finally:
        os.close(notice)
