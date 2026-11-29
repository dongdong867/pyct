"""A user's seed as the seeds request shows it: its shape, so the model cannot copy its values."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from pyct.binding.seed_keys import ARGS_KEY, CLASS_KEY

# how a value the shape writes as its type is named, by JSON's names for the types
_TYPE_NAMES: tuple[tuple[type, str], ...] = (
    (bool, "<bool>"),
    (int, "<int>"),
    (float, "<float>"),
    (str, "<str>"),
)


@dataclass
class _Open:
    """A dict or list being written: what writes each of its items, and the shapes written so far.

    Its items show after their keys when ``keys`` is set, in their places when ``placed``, and
    otherwise as each distinct shape once.
    """

    parts: Iterator[_Open | str]
    brackets: str
    keys: tuple[object, ...] | None = None
    placed: bool = False
    shapes: list[str] = field(default_factory=list)

    def joined(self) -> str:
        opening, closing = self.brackets
        if self.keys is not None:
            pairs = zip(self.keys, self.shapes, strict=True)
            return opening + ", ".join(f"{json.dumps(str(k))}: {s}" for k, s in pairs) + closing
        if self.placed:
            return opening + ", ".join(self.shapes) + closing
        if not self.shapes:
            return self.brackets
        key = "<str>: " if opening == "{" else ""
        return f"{opening}{key}{' | '.join(dict.fromkeys(self.shapes))}{closing}"


def seed_shape(seed: Mapping[str, object], self_name: str | None) -> str:
    """The seed written as JSON with each value as its type, such as ``{"x": <int>}``.

    The keys show by name in the seed, in ``seed[self_name]`` and in an object form, whose
    ``"__class__"`` shows as written, and its ``"__args__"`` list each item in its place. A plain
    dict is ``{<str>: V}`` and any other list ``[V | W]``, each distinct item shape once, in
    first-seen order.
    """
    # the seed checks take a seed nested deeper than Python's recursion limit
    opened = [_named(seed, self_name)]
    while True:
        part = next(opened[-1].parts, None)
        if isinstance(part, _Open):
            opened.append(part)
        elif part is not None:
            opened[-1].shapes.append(part)
        else:
            shape = opened.pop().joined()
            if not opened:
                return shape
            opened[-1].shapes.append(shape)


def _part(value: object, named: bool = False) -> _Open | str:
    """What writes ``value``: its type, or the dict or list to write item by item."""
    if isinstance(value, Mapping):
        if named or isinstance(value.get(CLASS_KEY), str):
            return _named(value, None)
        return _Open((_part(item) for item in value.values()), "{}")
    if isinstance(value, list | tuple):
        return _Open((_part(item) for item in value), "[]", placed=named)
    return _type_name(value)


def _named(value: Mapping[str, object], self_name: str | None) -> _Open:
    """A dict whose keys show, as the seed's, an object form's and ``seed[self_name]``'s do."""
    parts = (_named_item(key, item, self_name) for key, item in value.items())
    return _Open(parts, "{}", keys=tuple(value))


def _named_item(key: object, item: object, self_name: str | None) -> _Open | str:
    """A shown key's item: a form's class name as written, its ``"__args__"`` list with each
    item in its place, ``self_name``'s dict with its keys, and any other item as its shape."""
    if key == CLASS_KEY and isinstance(item, str):
        return json.dumps(item)
    args = key == ARGS_KEY and isinstance(item, list)
    return _part(item, named=args or (self_name is not None and key == self_name))


def _type_name(value: object) -> str:
    """A value that holds no other as its type, such as ``<int>``; JSON writes it, so it is a
    bool, a number, a str or None."""
    for kind, name in _TYPE_NAMES:
        if isinstance(value, kind):
            return name
    return "<null>"
