"""A call in the target's package into code pyct cannot see inside, that takes a tracked value
and gives back an answer without it.

`pyct.intercept` writes such a call ``f(a, b)`` as
``__pyct_answer__(__pyct_called__(f)(__pyct_given__(a), __pyct_given__(b)), "f")``:
``called`` notes that a call starts and whether pyct can see inside its
callee, and takes the call's constant arguments, each by its place, and its
keyword names, each argument that is not a constant passes through ``given``,
and ``answer`` reads the call's answer, told where only a plain one shows a
loss, as for a call that is a statement by itself, whose answer the target
leaves unused. The callee runs from the target's own frame, with no frame of
pyct's above it, and every function here hands back what it was given, but for
a plain dict's own `get`, which ``called`` hands back as the router that reads
it as a lookup (`pyct.core.entry.lookups`), and
that records the loss of a lookup it does not follow itself.

pyct sees inside a function of the target's package, whose module runs with
the builtins pyct binds, so a call of one, reached directly or through at
most `_MOST_WRAPPED` of a bound method, a `functools.partial`, a function or
`functools.lru_cache` wrapper that holds it in its own ``__wrapped__``, as
`functools.wraps` writes it, a `functools.singledispatchmethod`'s method, or
its class's `__call__`, is not judged: the calls and operations inside it
are, so a cached answer of `functools.lru_cache` records nothing. Any other
callee is, as one written in C or one outside the target's package
(run-quiet-loss-downgrade). Its answer is a loss when an argument is a
tracked value, or a list or tuple holding one among its first `MOST_ITEMS`
items, or a dict among its first `MOST_ITEMS` entries, key or value, no fork
or downgrade was recorded once the last argument was in hand, which is one
the call made inside itself, and the answer is plain data, a plain int,
float, bool, str or bytes, or a list, tuple, set, frozenset or dict holding
only those (`losses.is_plain_data`). Unless the call is a statement by itself, a
`getattr` of a name written out, a tracked list's or dict's own method, or a call
that changed a tracked list or dict, a None answer is a loss too, and so is
any other that is none of the call's arguments nor its receiver and gives no
tracked value back, as far as `pyct.core.entry.carried` can tell. No rewrite stands for
an answer that is not plain: its run says what it was, under the call's name, with the tracked
values going in (`losses.unfit_call`). The loss is a
downgrade named by the callee as the call writes it, at the call's site, in
the sink of the call's first tracked value. While a live input records loss
runs, a judged call keeps its callee and writes each argument, as JSON text and as
the call's name takes it, as it is given, its receiver first when its callee is a bound method or a
method written in C that belongs to an object, while the call has started
fewer than 3 times in the input, and a loss records its run
(`pyct.core.entry.losses`). A judged call of a function with a version in use also keeps its
receiver and each argument as it is given, a list or dict as a copy, and its answer may come
back tracked, with no downgrade (`pyct.core.entry.calls_in_use`). Each tracked list or dict a
judged call is given is checked once it answers (`pyct.core.entry.changed_arguments`), and a
live input that records loss runs also records the run of a call that changed one
(`pyct.core.entry.losses`).

The calls start and answer in the order Python runs them, so the calls
that started and have not answered are a stack, one per thread, and each
answer takes the newest call its own frame started: a call inside an
argument starts after the call around it and answers before that call's
next argument. A call that raises never answers. Its entry is dropped, with
the entries above it, when its frame starts a call at the same place again,
or when a call of a frame below it takes an argument or answers, once the
frame that left it has returned. A stack keeps its newest `MOST_OPEN`
entries. A call of the target's that starts drops every thread's open calls
(``forget``). The count of forks and downgrades the watch reads is the
process's, on every thread (`escapes.RECORDED`). While the interpreter shuts
down, as a target's tracer can still run, each function hands its value
back and does nothing else: the modules it reads may be cleared by then, and
the function holds what tells it so.
"""

from __future__ import annotations

import functools
import itertools
import sys
import threading
import types
from collections.abc import Callable
from typing import cast

from pyct.core.entry import changed_arguments, lookups, losses
from pyct.core.entry.bases import TRACKED_CLASSES
from pyct.core.entry.carried import MRO_OF, NAMESPACE_OF, may_carry
from pyct.core.entry.going_in import Arguments, Held, Written
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import Downgrade, caller_site
from pyct.core.foundation.package_builtins import binds

# Python's own, which each watched call reads: the target may put others in `builtins` while
# one of its calls runs
_any, _id, _len, _next, _range, _set, _type = any, id, len, next, range, set, type
_dict, _list, _tuple = dict, list, tuple
_classmethod, _staticmethod = classmethod, staticmethod
_PARTIAL = functools.partial
_dict_get = dict.get
# the type of a `functools.lru_cache` wrapper, which holds what it wraps as a function does
_LRU_WRAPPER = functools._lru_cache_wrapper  # pyrefly: ignore[missing-attribute]
# what a `functools.singledispatchmethod` read off a class or an instance gives from Python 3.14
# on: its own ``_unbound`` holds the descriptor, whose ``func`` is the method; before 3.14 it
# gives a function that holds the method in ``__wrapped__``
_DISPATCH_BOUND = getattr(functools, "_singledispatchmethod_get", None)
_DISPATCH_METHOD = functools.singledispatchmethod
_chain, _islice = itertools.chain, itertools.islice


class _Open:
    """One call that started and has not answered: the frame that started it and the instruction it
    started at, whether its callee is judged, its first tracked value, how many forks and downgrades
    the process had recorded when its last argument was in hand, and, while a live input records
    loss runs, its callee and what it writes of its arguments (`pyct.core.entry.going_in.Written`),
    and, for a call with a version in use, what it keeps for it
    (`pyct.core.entry.going_in.Held`), and, for a judged call, the place its next argument takes,
    the constant arguments by place and how many of them that place is past, the place of its first
    value and whether it checks the tracked lists and dicts it is given, which it does unless its
    callee is a tracked list's or dict's own method (`pyct.core.entry.changed_arguments`), and the
    identity of each argument it is given that is not a constant."""

    __slots__ = (
        "at",
        "callee",
        "checks",
        "constants",
        "count",
        "first",
        "frame",
        "held",
        "judged",
        "keywords",
        "noted",
        "passed",
        "place",
        "skipped",
        "tracked",
        "written",
    )

    def __init__(
        self,
        frame: types.FrameType,
        judged: bool,
        count: int,
        constants: tuple[tuple[int, object], ...],
        keywords: tuple[str, ...],
    ) -> None:
        self.frame = frame
        self.at = frame.f_lasti
        self.judged = judged
        self.tracked: object = None
        self.count = count
        self.callee: object = None
        self.written: Written | None = None
        self.held: Held | None = None
        # identities alone: the caller holds each argument until the call returns
        self.passed: list[int] = []
        self.noted: changed_arguments.Noted | None = None
        self.checks = False
        self.place = 1
        self.first = 1
        self.constants = constants
        self.skipped = 0
        self.keywords = keywords


class _Calls(threading.local):
    """One thread's open calls, the newest last, and the round of ``forget`` they belong to."""

    def __init__(self) -> None:
        self.open: list[_Open] = []
        self.round = _ROUND[0]


# the most calls one thread's stack keeps open, the newest
MOST_OPEN = 4096
# the most items of a list, tuple or dict passed to a call that are read for a tracked value
MOST_ITEMS = 64
# the most wrappers a callee is unwrapped through to the function it calls
_MOST_WRAPPED = 8
# how many times the open calls were dropped, which a thread's stack from before is out of
_ROUND = [0]
_CALLS = _Calls()


def forget() -> None:
    """Drop every call still open on every thread, as a call of the target's that starts
    does."""
    _ROUND[0] += 1


def called[Callee](
    callee: Callee,
    constants: tuple[tuple[int, object], ...] = (),
    keywords: tuple[str, ...] = (),
    /,
    *,
    _ending: Callable[[], bool] = sys.is_finalizing,
) -> Callee:
    """A call's callee: the call starts, noting whether its callee is judged. ``constants`` are
    its constant arguments, each with its place, and ``keywords`` its keyword names."""
    if _ending():
        return callee
    calls = _calls()
    frame = sys._getframe(1)
    call = _Open(frame, _judged(callee), escapes.RECORDED[0], constants, keywords)
    if call.judged:
        call.written = losses.watching(frame, callee)
        call.callee = callee
        call.checks = not changed_arguments.follows(callee)
        receivers = losses.receivers_of(callee)
        if receivers:
            call.first = 0
            if call.checks:
                call.noted = changed_arguments.noted(None, 0, receivers[0])
        call.held = losses.held_for(callee, receivers)
    _drop_left_at(calls, call)
    if _len(calls) == MOST_OPEN:
        del calls[0]
    calls.append(call)
    return lookups.routed(callee)


def given[Value](value: Value, /, *, _ending: Callable[[], bool] = sys.is_finalizing) -> Value:
    """An argument of the frame's newest open call, the tracked value it is or holds noted when
    the call is judged and has none yet."""
    if _ending():
        return value
    top = _top(_calls(), sys._getframe(1))
    if top is None:
        return value
    if top.judged:
        if top.tracked is None:
            top.tracked = _tracked_in(value)
        top.passed.append(_id(value))
        _pass_constants(top)
        if top.checks:
            top.noted = changed_arguments.noted(top.noted, top.place, value)
        top.place += 1
        _keep(top, value)
    top.count = escapes.RECORDED[0]
    return value


def _pass_constants(call: _Open) -> None:
    """Keep the constant arguments written before the next argument the watch is given, or after
    the last one, and move the call's next place past them."""
    constants = call.constants
    while call.skipped < _len(constants) and constants[call.skipped][0] == call.place:
        _keep(call, constants[call.skipped][1])
        call.skipped += 1
        call.place += 1


def _keep(call: _Open, value: object) -> None:
    """Add an argument to those the call keeps: written, while a live input records loss
    runs, and held, for a call with a version in use."""
    if call.written is None and call.held is None:
        return
    holds = _tracked_in(value) is not None
    if call.written is not None:
        call.written.add(value, holds)
    if call.held is not None:
        call.held.add(value, holds)


def answer[Result](
    result: Result,
    name: str,
    plain_only: bool = False,
    /,
    *,
    _ending: Callable[[], bool] = sys.is_finalizing,
) -> Result:
    """The call's answer, handed back, once a change it made to a tracked list or dict it was
    given is recorded, unless a version in use stood for the call, and a loss it shows, under
    ``name``. ``plain_only`` says only a plain answer shows a loss: the call is a statement by
    itself, so no code of the target's reads the answer, or a `getattr` of a name written out,
    whose answer depends on the value's type."""
    if _ending():
        return result
    calls = _calls()
    top = _top(calls, sys._getframe(1))
    if top is None:
        return result
    calls.pop()
    tracked = top.tracked
    # read before the answer is judged: a list or dict the check reads may be one the call changed
    changed = [] if top.noted is None else changed_arguments.changed(top.noted)
    shows, plain = _shows(top, result, plain_only or bool(changed))
    if not shows and not changed:
        return result
    if shows and not plain:
        _lose_not_plain(top, name, result)
        return result
    lost = Downgrade(name=name, site=caller_site())
    got = _heard(top, lost, result, changed)
    if not shows:
        return result
    sink = tracked.sink  # pyrefly: ignore[missing-attribute]
    if got is not result:
        escapes.escape_keys(sink, (tracked,))
        # the answer itself, tracked: of the answer's own type
        return cast(Result, got)
    escapes.lost(sink, lost, (tracked,))
    return result


def _shows(top: _Open, result: object, plain_only: bool) -> tuple[bool, bool]:
    """Whether the answer of a call shows a loss, and whether that answer is plain data. It shows
    one when the call took a tracked value and recorded nothing, and the answer is plain data,
    or one the target reads that lost the value (`_lost_by`). Only a plain answer shows one
    where ``plain_only`` says so, as for a call that changed a list or dict, which its change
    names, and from a tracked list's or dict's own method, which pyct follows. The answer of any
    other call is not read: reading it through costs as much as it is long."""
    if top.tracked is None or escapes.RECORDED[0] != top.count:
        return False, False
    if losses.is_plain_data(result):
        return True, True
    lost = not plain_only and top.checks and (result is None or _lost_by(top, result))
    return lost, False


def _lost_by(top: _Open, result: object) -> bool:
    """Whether an answer that is neither plain data nor None lost the value: it is none of the
    call's arguments nor its receiver, and the check finds no way it gives a tracked value back
    (`pyct.core.entry.carried`)."""
    if _id(result) in top.passed:
        return False
    if _any(owner is result for owner in losses.receivers_of(top.callee)):
        return False
    return not may_carry(result)


def _lose_not_plain(top: _Open, name: str, result: object) -> None:
    """Record the loss of a judged call whose answer is not plain data, unless a version in use
    stood for a None answer (`pyct.core.entry.losses.unfit_call`). It is a note alone
    (`Downgrade`), so it goes into the sink as it is, past `escapes.lost`: no walk key escapes,
    and no call around counts it."""
    lost = Downgrade(name=name, site=caller_site(), not_plain=True)
    _pass_constants(top)
    held = top.held
    naming = None if held is None else held.naming
    arguments = Arguments(
        None if held is None else held.given,
        keywords=top.keywords,
        parts=None if naming is None else naming.parts,
    )
    if losses.unfit_call(lost, top.callee, result, top.written, arguments):
        top.tracked.sink.append(lost)  # pyrefly: ignore[missing-attribute]


def _heard(top: _Open, lost: Downgrade, result: object, changed: changed_arguments.Noted) -> object:
    """What the target gets from the call's loss (`pyct.core.entry.losses.call_lost`); the change
    is recorded unless a version in use stood for it."""
    _pass_constants(top)
    at = tuple((changed_arguments.position(place, top.first), each) for place, each in changed)
    held = top.written
    values, unkept = (None, False) if held is None else (held.values, held.unkept)
    given = None if top.held is None or not top.held.plain else top.held.given
    arguments = Arguments(given, at, top.keywords, unkept)
    got, stood = losses.call_lost(lost, values, result, top.callee, arguments)
    if changed and not stood:
        changed_arguments.record(changed, top.callee, lost.name)
    return got


def _calls() -> list[_Open]:
    """This thread's open calls, none from before the last ``forget``."""
    held = _CALLS
    if held.round != _ROUND[0]:
        held.open = []
        held.round = _ROUND[0]
    return held.open


def _drop_left_at(calls: list[_Open], call: _Open) -> None:
    """Drop the call the frame left open at the place ``call`` starts, and every call after it:
    the frame runs that place again, so none of them answers. The search passes the calls of
    frames that have returned, and stops at a call of a frame below, still running."""
    below: set[int] | None = None
    for at in _range(_len(calls) - 1, -1, -1):
        frame = calls[at].frame
        if frame is call.frame:
            if calls[at].at == call.at:
                del calls[at:]
                return
            continue
        # most often the caller's own call, the one the frame runs inside
        if frame is call.frame.f_back:
            return
        if below is None:
            below = _frames_below(call.frame)
        if _id(frame) in below:
            return


def _frames_below(frame: types.FrameType) -> set[int]:
    """The frames below ``frame`` on its thread's stack, which are still running."""
    below: set[int] = _set()
    caller = frame.f_back
    while caller is not None:
        below.add(_id(caller))
        caller = caller.f_back
    return below


def _top(calls: list[_Open], frame: types.FrameType) -> _Open | None:
    """The newest call ``frame`` started, after the calls above it are dropped: each one left
    open by a frame above that has since returned. None when ``frame`` has no call open, which
    leaves the stack as it was."""
    for at in _range(_len(calls) - 1, -1, -1):
        if calls[at].frame is frame:
            del calls[at + 1 :]
            return calls[at]
    return None


def _judged(callee: object) -> bool:
    """Whether a callee is one pyct cannot see inside: anything but a function of the target's
    package, reached through a bound method, a `functools.partial`, a wrapper that holds it in
    its own ``__wrapped__`` (`_wrapped`), a `functools.singledispatchmethod`'s method
    (`_dispatched`), a static or class method's function, or an object's own `__call__`
    (`_class_call`)."""
    function: object = callee
    for _ in _range(_MOST_WRAPPED + 1):
        kind = _type(function)
        if kind is types.FunctionType and binds(function.__builtins__):  # pyrefly: ignore[missing-attribute]
            return False
        if kind is types.FunctionType or kind is _LRU_WRAPPER:
            function = _wrapped(function)
            if function is None:
                return True
        elif kind is types.MethodType:
            function = function.__func__  # pyrefly: ignore[missing-attribute]
        elif kind is _PARTIAL:
            function = function.func  # pyrefly: ignore[missing-attribute]
        elif kind is _DISPATCH_BOUND:
            function = _dispatched(function)
        elif kind is _staticmethod or kind is _classmethod:
            # Python's own static or class method, as a `functools.singledispatchmethod` written
            # over one holds: its function
            function = function.__func__  # pyrefly: ignore[missing-attribute]
        else:
            function = _class_call(kind)
            if _type(function) is not types.FunctionType and _type(function) is not _LRU_WRAPPER:
                return True
    return True


def _class_call(kind: type) -> object:
    """The `__call__` the nearest class in ``kind``'s order holds, read from the classes' own
    namespaces past any metaclass's lookup and any descriptor's `__get__`, a static or class
    method's function unwrapped, else None."""
    for owner in MRO_OF(kind):
        held = NAMESPACE_OF(owner)
        if "__call__" in held:
            found = held["__call__"]
            unwrapped = _type(found) is _staticmethod or _type(found) is _classmethod
            return found.__func__ if unwrapped else found
    return None


def _dispatched(bound: object) -> object:
    """The method held by what a `functools.singledispatchmethod` gives from Python 3.14 on,
    read from the ``__dict__`` functools writes, else None: a subclass of
    `functools.singledispatchmethod` is not read."""
    unbound = _dict_get(bound.__dict__, "_unbound")  # pyrefly: ignore[missing-attribute]
    if _type(unbound) is not _DISPATCH_METHOD:
        return None
    return _dict_get(unbound.__dict__, "func")  # pyrefly: ignore[missing-attribute]


def _wrapped(wrapper: object) -> object:
    """What a function or a `functools.lru_cache` wrapper holds in its own ``__wrapped__``, as
    `functools.wraps`, `functools.update_wrapper` and `functools.lru_cache` write it, else
    None. Neither type can be subclassed, so its ``__dict__`` is Python's own."""
    return _dict_get(wrapper.__dict__, "__wrapped__")  # pyrefly: ignore[missing-attribute]


def _tracked_in(value: object) -> object:
    """The tracked value an argument is, or the first one a list or tuple holds among its first
    `MOST_ITEMS` items, or a dict among the keys and values of its first `MOST_ITEMS` entries,
    else None."""
    kind = _type(value)
    if kind in TRACKED_CLASSES:
        return value
    if kind is _list or kind is _tuple:
        items = _islice(value, MOST_ITEMS)  # pyrefly: ignore[no-matching-overload, bad-argument-type]
    elif kind is _dict:
        items = _chain.from_iterable(_islice(value.items(), MOST_ITEMS))  # pyrefly: ignore[missing-attribute]
    else:
        return None
    return _next((item for item in items if _type(item) in TRACKED_CLASSES), None)
