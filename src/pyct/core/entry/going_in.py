"""The values going into a run of a loss site, each as JSON text: a watched call's arguments as
the watch keeps them, and what such a call gives besides them (`pyct.core.entry.losses`)."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Sequence

from pyct.core.entry.bases import TRACKED_CLASSES
from pyct.core.entry.call_names import fixed_text
from pyct.core.entry.in_use import as_it_went_in
from pyct.core.entry.plain_json import json_text
from pyct.core.entry.recorded import MOST_VALUE
from pyct.core.foundation.branch import Changed, GoingIn

_type = type


@dataclasses.dataclass(frozen=True)
class Arguments:
    """A call's arguments besides what the watch wrote: as it was given them, for a function with
    a version in use, each list or dict it changed, by its position among them, a receiver
    first (`pyct.core.entry.changed_arguments`), the names of the last ones, which the call
    passed by keyword, and whether one the watch was writing was not kept, which leaves it none
    written. For a function a call of which has a version in use, each argument as the part of
    the call's name it makes, as `Written.parts`."""

    given: Sequence[object] | None = None
    changed: tuple[tuple[int, object], ...] = ()
    keywords: tuple[str, ...] = ()
    unkept: bool = False
    parts: Sequence[GoingIn | str | None] | None = None


def written(values: list[GoingIn], value: object) -> list[GoingIn] | None:
    """``values`` with an argument the watch was given added, as JSON text, or None when it is not
    kept."""
    with contextlib.suppress(Exception):
        text = json_text(value, MOST_VALUE)
        if text is not None:
            values.append(GoingIn(f"arg{len(values) + 1}", text, _type(value) in TRACKED_CLASSES))
            return values
    return None


class Written:
    """What a watched call writes of its arguments, as it is given them, while a live input
    records loss runs: each as JSON text, ``values``, None once one is not kept, which ``unkept``
    says of an argument past the receiver, and each as the part of the call's name it makes,
    ``parts``, for an answer that is not plain data (`pyct.core.entry.call_names`)."""

    __slots__ = ("parts", "unkept", "values")

    def __init__(self, receivers: Sequence[object]) -> None:
        self.values: list[GoingIn] | None = []
        self.parts: list[GoingIn | str | None] = []
        self.unkept = False
        for receiver in receivers:
            self.values = written([], receiver)
            self.parts.append(_part(receiver, _type(receiver) in TRACKED_CLASSES))

    def add(self, value: object, holds_tracked: bool) -> None:  # noqa: FBT001
        """Write an argument, which is or holds a tracked value when ``holds_tracked``."""
        if self.values is not None:
            self.values = written(self.values, value)
            self.unkept = self.values is None
        self.parts.append(_part(value, holds_tracked))


class Held:
    """What a watched call with a version in use keeps as it is given its arguments, a receiver
    first: each as it went in (`pyct.core.entry.in_use.as_it_went_in`), ``plain`` when its
    function has a version in use, and, when a call of its function has one by name, each as the
    part of the call's name it makes, past the call's first starts too."""

    __slots__ = ("given", "naming", "plain")

    def __init__(self, receivers: Sequence[object], *, plain: bool, named: bool) -> None:
        self.given = [as_it_went_in(each) for each in receivers]
        self.plain = plain
        self.naming = Written(receivers) if named else None

    def add(self, value: object, holds_tracked: bool) -> None:  # noqa: FBT001
        """Keep an argument, which is or holds a tracked value when ``holds_tracked``."""
        self.given.append(as_it_went_in(value))
        if self.naming is not None:
            self.naming.add(value, holds_tracked)


def _part(value: object, holds_tracked: bool) -> GoingIn | str | None:  # noqa: FBT001
    """An argument as a call's name takes it: a value going in when it is or holds a tracked
    one, else its text; None when pyct cannot write it down."""
    if not holds_tracked:
        return fixed_text(value)
    values = written([], value)
    return None if values is None else values[0]


def changes_of(
    values: Sequence[GoingIn] | None, changed: tuple[tuple[int, object], ...]
) -> tuple[Changed, ...] | None:
    """Each changed list or dict as its JSON text after the call, under its name among
    ``values``; None when ``values`` or a text is not kept."""
    if not changed:
        return ()
    if values is None:
        return None
    changes = []
    for at, each in changed:
        text = json_text(each, MOST_VALUE)
        if text is None:
            return None
        changes.append(Changed(values[at].name, text))
    return tuple(changes)


def by_keyword(values: list[GoingIn], keywords: tuple[str, ...]) -> list[GoingIn]:
    """``values``, every argument of a call, the last ones each with its keyword's name."""
    first = len(values) - len(keywords)
    named = zip(values[first:], keywords, strict=True)
    return values[:first] + [dataclasses.replace(each, keyword=name) for each, name in named]


def all_written(given: Sequence[object]) -> list[GoingIn] | None:
    """Each argument as `written` writes it, or None when one is not kept."""
    values: list[GoingIn] | None = []
    for value in given:
        if values is None:
            return None
        values = written(values, value)
    return values


def operand_values(operands: tuple[object, ...]) -> tuple[GoingIn, ...] | None:
    """Each operand as a value going in, by its position, or None when one is not kept."""
    values = []
    for at, value in enumerate(operands, start=1):
        text = json_text(value, MOST_VALUE)
        if text is None:
            return None
        values.append(GoingIn(f"arg{at}", text, _type(value) in TRACKED_CLASSES))
    return tuple(values)
