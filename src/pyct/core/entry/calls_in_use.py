"""The versions in use: a called function's version, which stands for its answers, in a call that
runs in a process of its own (`pyct.core.entry.losses` calls this module as it hears each loss).

An upper layer puts each called function's version in use in
`pyct.core.entry.in_use.VERSIONS_IN_USE`, by the function's module and
qualified name, before an input starts; `start` reads it then.
`pyct.core.entry.losses` loads this module only then, when the table holds a
version and the input's call runs alone, so that a plain run loads none of
it. While the input is live and its call runs alone, each time a loss site
calls a function with a version in use, the target's real answer is
computed as it would be with no version, then the version is called on the
values going in as they are, tracked ones included, by position: an
operation's receiver and other operands, a `math` call's arguments, or a
watched call's receiver and arguments as the watch was given them, each
list or dict as a copy made then (`pyct.core.entry.in_use.as_it_went_in`).
Each fork, fact and downgrade the version records is placed at the site,
and each fork it records is marked ``summary``.

The two answers are compared by their JSON text, a tuple's written as a
JSON array (`pyct.core.entry.plain_json.answer_text`). On a match the target
gets the real answer tracked with the version's term, and no downgrade is
recorded there; for a tuple or list, a new one of the real answer's type
whose real items are each tracked with the term of the version's item at
its place, a version item with no term leaving its real item plain. A
version answer with no term, or with no item that has one, leaves the real
answer as it is, and the downgrade is recorded as before. On a mismatch, a raise of an
``Exception``, or a call that runs past its time limit
(`pyct.core.entry.in_use.VersionTimeLimitError`), the target gets the real
answer plain, the downgrade is recorded as before, the function's version is
not used again in the input at any site, and the caller is handed a
`VersionDrop`. A raise that is neither an ``Exception`` nor a
``KeyboardInterrupt`` while the version runs, the input's deadline, drops
the version when it had run ``VERSION_SECONDS``: its drop goes into the input's sink, and the
raise passes on. A deadline sooner, and a ``KeyboardInterrupt``, pass on alone.

A version does not apply, and the target gets the real answer as before,
while any version runs, so that a version that reaches a call of a function
in use does not call that function's version; when the values going in were
not kept; and when the real answer is not one a version can stand for
(`pyct.core.entry.in_use.stands_for`), so that the target never loses a
subclass's own attributes.
"""

from __future__ import annotations

import contextlib
import itertools
import reprlib
import time
from collections.abc import Sequence
from typing import Any, cast, override

from pyct.core.entry import in_use
from pyct.core.entry.in_use import (
    VERSION_SECONDS,
    VERSIONS_IN_USE,
    VersionInUse,
    VersionTimeLimitError,
    answer_items,
    stands_for,
)
from pyct.core.entry.plain_copy import SCALARS
from pyct.core.entry.plain_json import answer_text
from pyct.core.foundation.branch import (
    BranchSink,
    Callee,
    Downgrade,
    DropReason,
    Site,
    VersionDrop,
    placed_at,
)
from pyct.core.lists.list_state import plain
from pyct.core.numbers.ints import ConcolicInt

# the containers a drop's text reads beside a dict, the items it reads of each, one past those
# `reprlib` writes, and how many levels deep, as `reprlib` writes them
_SEQUENCES = (list, tuple, set, frozenset)
_SHOWN, _DEEPEST = 7, 6


class _Live:
    """The live input's versions in use, when its call runs alone, none else, the functions whose
    versions it dropped, and its sink, where a drop that cannot be handed back goes."""

    __slots__ = ("dropped", "sink", "versions")

    def __init__(self) -> None:
        self.versions: dict[str, VersionInUse] = {}
        self.dropped: set[str] = set()
        self.sink: BranchSink | None = None


LIVE = _Live()


def start(sink: BranchSink, *, alone: bool) -> None:
    """An input goes live, its drops going into ``sink``: its call uses the versions in
    `VERSIONS_IN_USE` now when it runs ``alone`` in a process of its own."""
    LIVE.versions = dict(VERSIONS_IN_USE) if alone else {}
    LIVE.dropped = set()
    LIVE.sink = sink


def forget() -> None:
    """The live input ends: no version is in use until the next `start`."""
    LIVE.versions = {}
    LIVE.dropped = set()
    LIVE.sink = None


def in_use_now(name: str) -> bool:
    """Whether the function ``name`` has a version in use in the live input, not dropped."""
    return name in LIVE.versions and name not in LIVE.dropped


def answered(
    lost: Downgrade, callee: Callee | None, values: Sequence[object] | None, real: object
) -> tuple[object, VersionDrop | None]:
    """What the target gets at the loss ``lost`` of a call of ``callee``, given the values going
    in, None when none were kept, and the real answer: the real answer tracked on a match, else
    the real answer; and the drop, when the version was dropped on this call."""
    with contextlib.suppress(Exception):
        name = None if callee is None else callee.name
        version = None if name is None or not in_use_now(name) else LIVE.versions[name]
        if version is None or not _applies(values, real):
            return real, None
        return _versioned(lost.site, cast(str, name), version, cast(Sequence[object], values), real)
    return real, None


def _applies(values: Sequence[object] | None, real: object) -> bool:
    """Whether the version is tried on this call: no version running, the values going in kept,
    and a real answer a version can stand for."""
    return not in_use.USING.forming and values is not None and stands_for(real)


def _versioned(
    site: Site, name: str, version: VersionInUse, values: Sequence[object], real: object
) -> tuple[object, VersionDrop | None]:
    """The version run on ``values`` at the site, and its answer compared with the real one."""
    started = time.monotonic()
    try:
        got = placed_at(site, lambda: _running(version, values))
    except VersionTimeLimitError:
        return real, _dropped(site, name, real, "", DropReason.TIMEOUT)
    except Exception as error:
        return real, _dropped(site, name, real, type(error).__name__, DropReason.RAISED)
    except KeyboardInterrupt:
        raise
    except BaseException:
        # the input's deadline, which is the version's fault only when it had run its limit
        if time.monotonic() - started >= VERSION_SECONDS:
            _sunk(_dropped(site, name, real, "", DropReason.TIMEOUT))
        raise
    text = answer_text(got)
    if text is None or text != answer_text(real):
        return real, _dropped(site, name, real, _written(got), DropReason.MISMATCH)
    if type(real) is list or type(real) is tuple:
        return _tracked_items(got, real), None
    if type(got) not in SCALARS:
        return real, None
    made = _made(got, real)
    in_use.gave((made,))
    return made, None


def _tracked_items(got: object, real: object) -> object:
    """The target's tuple or list, as the version answered ``got`` and the call ``real``: a new one
    of the real answer's type, each real item tracked where the version's item is, or the real
    answer itself when none is."""
    items = [
        _made(each, item) if type(each) in SCALARS else item
        for each, item in zip(answer_items(got), answer_items(real), strict=True)
    ]
    made = [item for item in items if type(item) in SCALARS]
    if not made:
        return real
    in_use.gave(made)
    return items if type(real) is list else tuple(items)


def _made(got: object, real: object) -> object:
    """The real value tracked with the term of the version's tracked value ``got``."""
    tracked = cast(ConcolicInt, got)
    # the real value is of the version value's kind, as their JSON texts are one
    return type(tracked).made(cast(int, real), tracked.expression, tracked.sink)


def _running(version: VersionInUse, values: Sequence[object]) -> object:
    """The version's answer for the values going in, each fork it records marked."""
    in_use.USING.forming = True
    try:
        return version.version(*values)
    finally:
        in_use.USING.forming = False


def _sunk(drop: VersionDrop) -> None:
    """A drop the caller is never handed, as a raise passes on, put in the input's sink."""
    sink = LIVE.sink
    if sink is not None:
        with contextlib.suppress(Exception):
            sink.append(drop)


def _written(value: object) -> str:
    """A value as Python writes it, cut short (`reprlib`), read as plain values first (`_plain`),
    so that the tracked values it holds record nothing as it is written, or its type's name when
    that raises."""
    with contextlib.suppress(Exception):
        return reprlib.repr(_plain(value, _DEEPEST))
    return type(value).__name__


class _Cut:
    """What stands for the parts of an answer deeper than a drop's text reads."""

    @override
    def __repr__(self) -> str:
        return "..."


def _plain(value: object, depth: int) -> object:
    """A value with each tracked scalar its plain value, and a list, tuple, set, frozenset or
    dict a new one of Python's own with its first `_SHOWN` items, each read so, ``depth``
    levels deep: each read through its base type, never its own methods, so that reading it
    records nothing. Another value as it is."""
    held: Any = plain(value)
    kind = type(held)
    if not issubclass(kind, (dict, *_SEQUENCES)):
        return held
    if depth <= 0:
        return _Cut()
    if issubclass(kind, dict):
        pairs = itertools.islice(dict.items(held), _SHOWN)
        return {_plain(key, depth - 1): _plain(item, depth - 1) for key, item in pairs}
    base = next(each for each in _SEQUENCES if issubclass(kind, each))
    items = itertools.islice(base.__iter__(held), _SHOWN)
    return base(_plain(item, depth - 1) for item in items)


def _dropped(site: Site, name: str, real: object, got: str, reason: DropReason) -> VersionDrop:
    """Drop the function's version for the rest of the input: the drop, its run not yet placed."""
    LIVE.dropped.add(name)
    return VersionDrop(site, name, _written(real), got, reason)
