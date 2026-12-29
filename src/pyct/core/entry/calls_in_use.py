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
values going in as they are, tracked ones included, each keyword argument of a
watched call by its name and the others by position: an
operation's receiver and other operands, a `math` call's arguments, or a
watched call's receiver and arguments as the watch was given them, each
list or dict as a copy made then (`pyct.core.entry.in_use.as_it_went_in`).
Each fork, fact and downgrade the version records is placed at the site,
and each fork it records names the function.

The two answers are compared by their JSON text, a tuple's written as a
JSON array (`pyct.core.entry.plain_json.answer_text`). On a match the target
gets the real answer tracked with the version's term, and no downgrade is
recorded there; for a tuple or list, a new one of the real answer's type
whose real items are each tracked with the term of the version's item at
its place, a version item with no term leaving its real item plain. A
version answer with no term, or with no item that has one, leaves the real
answer as it is, and the downgrade is recorded as before; so does a real answer the version
cannot stand for, which a tracked answer the call gave back keeps tracked. A watched call that
changed a tracked list or dict it was given (`pyct.core.entry.changed_arguments`) has the
version's copy of each compared after the answer, by JSON text too. On a match each real item,
a dict's keys and values both, that a version item with a term stands for is replaced in place by
the real item tracked with that term, and the version stood for the call, so the change records
no downgrade, when each such list or dict got a tracked item. On a mismatch, a raise of an
``Exception``, or a call that runs past its time limit
(`pyct.core.entry.in_use.VersionTimeLimitError`), the target gets the real
answer plain, the downgrade is recorded as before, the function's version is
not used again in the input at any site, and the caller is handed a
`VersionDrop`, which names the changed argument the version got wrong. A raise that is
neither an ``Exception`` nor a ``KeyboardInterrupt`` while the version runs, the input's
deadline, drops the version when it had run ``VERSION_SECONDS``: its drop goes into the input's
sink, and the raise passes on. A deadline sooner, and a ``KeyboardInterrupt``, pass on alone.

A watched call that answered None or an object has its version under the call's name, such as
``re.match('a+b', _)`` (`pyct.core.entry.call_names`), tried by `answered_unfit`: it runs on a
copy of each tracked value going in, in the order of the name's ``_``, and only says which of
the two the call gives, None or True. The target gets the call's own answer either way. A
version that says the other one, raises or runs past its time limit is dropped as any other.

A version does not apply, and the target gets the real answer as before,
while any version runs, so that a version that reaches a call of a function
in use does not call that function's version; when the values going in were
not kept; and when the real answer is not one a version can stand for
(`pyct.core.entry.in_use.stands_for`), so that the target never loses a
subclass's own attributes, and the call changed no list or dict.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import reprlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast, override

from pyct.core.entry import changed_arguments, in_use
from pyct.core.entry.call_names import tracked_places
from pyct.core.entry.going_in import Arguments
from pyct.core.entry.in_use import (
    VERSION_SECONDS,
    VERSIONS_IN_USE,
    VersionInUse,
    VersionTimeLimitError,
    answer_items,
    as_passed,
    changed_parts,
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

    __slots__ = ("dropped", "named", "sink", "versions")

    def __init__(self) -> None:
        self.versions: dict[str, VersionInUse] = {}
        self.dropped: set[str] = set()
        self.sink: BranchSink | None = None
        # the functions a call of which has a version under the call's name
        self.named: frozenset[str] = frozenset()


LIVE = _Live()


def start(sink: BranchSink, *, alone: bool) -> None:
    """An input goes live, its drops going into ``sink``: its call uses the versions in
    `VERSIONS_IN_USE` now when it runs ``alone`` in a process of its own."""
    LIVE.versions = dict(VERSIONS_IN_USE) if alone else {}
    # a call's name has its arguments in parentheses, a function's name none
    LIVE.named = frozenset(name.partition("(")[0] for name in LIVE.versions if "(" in name)
    LIVE.dropped = set()
    LIVE.sink = sink


def forget() -> None:
    """The live input ends: no version is in use until the next `start`."""
    LIVE.versions = {}
    LIVE.dropped = set()
    LIVE.sink = None
    LIVE.named = frozenset()


def in_use_now(name: str) -> bool:
    """Whether the function ``name`` has a version in use in the live input, not dropped."""
    return name in LIVE.versions and name not in LIVE.dropped


def names_calls() -> bool:
    """Whether the live input has a version in use under a call's name."""
    return bool(LIVE.named)


def has_named(function: str | None) -> bool:
    """Whether a call of ``function`` has a version under its name in the live input."""
    return function in LIVE.named


@dataclass(frozen=True)
class Answered:
    """What the target gets at a loss, the drop when the version was dropped on this call, and
    whether the version stood for each list or dict the call changed."""

    got: object
    drop: VersionDrop | None = None
    stood: bool = False


def answered(
    lost: Downgrade, callee: Callee | None, arguments: Arguments, real: object
) -> Answered:
    """What the target gets at the loss ``lost`` of a call of ``callee``, given its arguments, the
    values going in None when none were kept, and the real answer: the real answer tracked on a
    match, else the real answer."""
    with contextlib.suppress(Exception):
        name = None if callee is None else callee.name
        if name is None or not in_use_now(name) or not _applies(arguments, real):
            return Answered(real)
        return _versioned(lost.site, name, arguments, real)
    return Answered(real)


def _applies(arguments: Arguments, real: object) -> bool:
    """Whether the version is tried on this call: no version running, the values going in kept,
    and a real answer a version can stand for or a list or dict the call changed."""
    return (
        in_use.USING.forming is None
        and arguments.given is not None
        and (stands_for(real) or bool(arguments.changed))
    )


def _versioned(site: Site, name: str, arguments: Arguments, real: object) -> Answered:
    """The version run at the site on a copy of each value going in, which leaves those as the
    call was given them for the run a drop is recorded with, and its answer and changed copies
    compared with the real ones."""
    values = cast(Sequence[object], arguments.given)
    ran = [in_use.as_it_went_in(each) for each in values]

    def dropped(got: str, reason: DropReason) -> VersionDrop:
        return _dropped(site, name, real, got, reason)

    got, drop = placed_at(site, lambda: _tried(name, ran, arguments.keywords, dropped))
    if drop is not None:
        return Answered(real, drop)
    text = answer_text(got)
    if text is None or text != answer_text(real):
        return Answered(real, _dropped(site, name, real, _written(got), DropReason.MISMATCH))
    drop = _changed_otherwise(site, name, ran, arguments.changed)
    if drop is not None:
        return Answered(real, drop)
    stood = [_tracked_change(name, ran[at], each) for at, each in arguments.changed]
    return Answered(_tracked_answer(name, got, real), None, bool(stood) and all(stood))


def answered_unfit(site: Site, name: str, arguments: Arguments, real: object) -> Answered:
    """What comes of a call that answered None or an object, by its name: the version under the
    name, run on a copy of each tracked value going in, those ``arguments`` names with ``_``, says
    which of the two the call gave. The target gets ``real`` itself; the version stood for the
    call when it said the same, and is dropped when it said otherwise, raised or ran too long."""
    with contextlib.suppress(Exception):
        given, parts = arguments.given, arguments.parts
        if not in_use_now(name) or in_use.USING.forming is not None:
            return Answered(real)
        if given is None or parts is None:
            return Answered(real)
        places = tracked_places(parts, arguments.keywords)
        ran = [in_use.as_it_went_in(given[at]) for at in places]

        def dropped(got: str, reason: DropReason) -> VersionDrop:
            # what the call gave, in the words of the two a version says
            was = "None" if real is None else "an object"
            return dataclasses.replace(_dropped(site, name, None, got, reason), value=was)

        got, drop = placed_at(site, lambda: _tried(name, ran, (), dropped))
        if drop is not None:
            return Answered(real, drop)
        if answer_text(got) != ("null" if real is None else "true"):
            return Answered(real, dropped(_written(got), DropReason.MISMATCH))
        return Answered(real, stood=True)
    return Answered(real)


def _tried(
    name: str,
    ran: Sequence[object],
    keywords: Sequence[str],
    dropped: Callable[..., VersionDrop],
) -> tuple[object, VersionDrop | None]:
    """The answer of the version of ``name`` for the values ``ran``, or the drop ``dropped``
    makes of its raise or its time limit."""
    started = time.monotonic()
    try:
        return _running(name, LIVE.versions[name], ran, keywords), None
    except VersionTimeLimitError:
        return None, dropped("", DropReason.TIMEOUT)
    except Exception as error:
        return None, dropped(type(error).__name__, DropReason.RAISED)
    except KeyboardInterrupt:
        raise
    except BaseException:
        # the input's deadline, which is the version's fault only when it had run its limit
        if time.monotonic() - started >= VERSION_SECONDS:
            _sunk(dropped("", DropReason.TIMEOUT))
        raise


def _changed_otherwise(
    site: Site, name: str, values: Sequence[object], changed: Sequence[tuple[int, object]]
) -> VersionDrop | None:
    """The drop for the first list or dict the version changed otherwise than the real call,
    named by its number in a line; None when each matched."""
    for at, container in changed:
        if answer_text(values[at]) != answer_text(container):
            drop = _dropped(site, name, container, _written(values[at]), DropReason.MISMATCH)
            return dataclasses.replace(drop, argument=changed_arguments.argument_number(at))
    return None


def _tracked_answer(name: str, got: object, real: object) -> object:
    """The target's answer, as the version of ``name`` answered ``got`` and the call ``real``."""
    if not stands_for(real):
        return real
    if type(real) is list or type(real) is tuple:
        return _tracked_items(name, got, real)
    if type(got) not in SCALARS:
        return real
    made = _made(got, real)
    in_use.gave(name, (made,))
    return made


def _tracked_items(name: str, got: object, real: object) -> object:
    """The target's tuple or list, as the version of ``name`` answered ``got`` and the call
    ``real``."""
    items = answer_items(real)
    if not _tracking(name, answer_items(got), items):
        return real
    return items if type(real) is list else tuple(items)


def _tracked_change(name: str, copy: object, real: object) -> bool:
    """Replace in place each item of the list or dict the call changed, a dict's keys and values
    both, by the real item tracked with the term of the version's item at its place, when that
    one has a term: whether any had. Each is written through the base type, so nothing is
    recorded, and a dict's pairs go back in their order."""
    parts = changed_parts(real)
    tracked = [
        _tracking(name, version_part, part)
        for version_part, part in zip(changed_parts(copy), parts, strict=True)
    ]
    if not any(tracked):
        return False
    if issubclass(type(real), dict):
        keys, values = parts
        pairs = cast("dict[object, object]", real)
        dict.clear(pairs)
        dict.update(pairs, zip(keys, values, strict=True))
    else:
        list.__setitem__(cast("list[object]", real), slice(None), parts[0])
    return True


def _tracking(name: str, version_items: Sequence[object], items: list[object]) -> bool:
    """Replace each of ``items`` by itself tracked with the term of the version's item at its
    place, when that one has a term: whether any had."""
    tracked: list[object] = []
    for at, version_item in enumerate(version_items):
        if type(version_item) in SCALARS:
            items[at] = _made(version_item, items[at])
            tracked.append(items[at])

    if tracked:
        in_use.gave(name, tracked)
    return bool(tracked)


def _made(got: object, real: object) -> object:
    """The real value tracked with the term of the version's tracked value ``got``."""
    tracked = cast(ConcolicInt, got)
    # the real value is of the version value's kind, as their JSON texts are one
    return type(tracked).made(cast(int, real), tracked.expression, tracked.sink)


def _running(
    name: str, version: VersionInUse, values: Sequence[object], keywords: Sequence[str]
) -> object:
    """The answer of the version of ``name`` for the values going in, each fork it records
    naming it."""
    positional, named = as_passed(values, keywords)
    in_use.USING.forming = name
    try:
        return version.version(*positional, **named)
    finally:
        in_use.USING.forming = None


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
