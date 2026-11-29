"""A user's seed as the seeds request shows it: its shape, so the model cannot copy its values."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from pyct.binding.seed_keys import ARGS_KEY, CLASS_KEY

# how a value the shape writes as its type is named, by JSON's names for the types
_TYPE_NAMES: tuple[tuple[type, str], ...] = (
    (bool, "<bool>"),
    (int, "<int>"),
    (float, "<float>"),
    (str, "<str>"),
)


@dataclass(frozen=True)
class _Open:
    """A value still to write, whether its keys show by name or its items in their places, and,
    for the seed itself, the parameter whose keys show by name too."""

    value: object
    named: bool = False
    self_name: str | None = None


@dataclass(frozen=True)
class _Close:
    """A dict or list whose items are written from ``start`` on, with its keys when they show
    by name, or its items in their places when ``placed``."""

    start: int
    brackets: str
    keys: tuple[object, ...] | None = None
    placed: bool = False

    def joined(self, shapes: list[str]) -> str:
        opening, closing = self.brackets
        if self.keys is not None:
            pairs = zip(self.keys, shapes, strict=True)
            return opening + ", ".join(f"{json.dumps(str(k))}: {s}" for k, s in pairs) + closing
        if self.placed:
            return opening + ", ".join(shapes) + closing
        if not shapes:
            return self.brackets
        key = "<str>: " if opening == "{" else ""
        return f"{opening}{key}{' | '.join(dict.fromkeys(shapes))}{closing}"


def seed_shape(seed: Mapping[str, object], self_name: str | None) -> str:
    """The seed written as JSON with each value as its type, such as ``{"x": <int>}``.

    The keys show by name in the seed, in ``seed[self_name]`` and in an object form, whose
    ``"__class__"`` shows as written, and its ``"__args__"`` list each item in its place. A plain
    dict is ``{<str>: V}`` and any other list ``[V | W]``, each distinct item shape once, in
    first-seen order. Written in a loop, not a call per level, so a seed as deep as the seed
    checks take is written too.
    """
    written: list[str] = []
    pending: list[_Open | _Close | str] = [_Open(seed, named=True, self_name=self_name)]
    while pending:
        step = pending.pop()
        if isinstance(step, str):
            written.append(step)
        elif isinstance(step, _Close):
            written[step.start :] = [step.joined(written[step.start :])]
        else:
            pending.extend(reversed(_steps(step, len(written))))
    [shape] = written
    return shape


def _steps(step: _Open, start: int) -> list[_Open | _Close | str]:
    """What writes ``step``'s value, in order: its type, or its items and then its close."""
    value = step.value
    if isinstance(value, Mapping):
        if step.named or isinstance(value.get(CLASS_KEY), str):
            items = [_item(step, key, item) for key, item in value.items()]
            return [*items, _Close(start, "{}", tuple(value))]
        return [*(_Open(item) for item in value.values()), _Close(start, "{}")]
    if isinstance(value, list | tuple):
        return [*(_Open(item) for item in value), _Close(start, "[]", placed=step.named)]
    return [_type_name(value)]


def _item(step: _Open, key: object, item: object) -> _Open | str:
    """A named dict's item: a form's class name as written, any other value still to write."""
    if key == CLASS_KEY and isinstance(item, str):
        return json.dumps(item)
    if key == ARGS_KEY and isinstance(item, list):
        return _Open(item, named=True)
    return _Open(item, named=step.self_name is not None and key == step.self_name)


def _type_name(value: object) -> str:
    """A value that holds no other as its type, such as ``<int>``; JSON writes it, so it is a
    bool, a number, a str or None."""
    for kind, name in _TYPE_NAMES:
        if isinstance(value, kind):
            return name
    return "<null>"
