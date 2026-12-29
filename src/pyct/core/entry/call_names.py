"""The name of a watched call whose answer is not plain data: the function with each fixed
argument written in and ``_`` for each tracked one, such as ``re.match('a+b', _)``
(`pyct.core.entry.losses.unfit_call`). Keyword arguments follow those by position, in the order
of their names. No name is given when pyct cannot write the call down in ``MOST_VALUE``
characters.

A fixed argument is written from its own type alone, so that no code of the target's runs: None,
a plain bool, int, float, str or bytes, a list, tuple, set, frozenset or dict of those, a member
of an enum that is an int or a str, by its value, or, for an argument that is none of these, the
call `copyreg` gives to make it again, such as ``re._compile('a+b', 32)``, when that call takes
only such data. The reducers used are those `copyreg.dispatch_table` held as this module was
imported, which is before pyct loads the target, so one the target registers is not run.
"""

from __future__ import annotations

import contextlib
import copyreg
import dataclasses
import enum
import functools
import re  # noqa: F401 -- registers the reducer of a compiled pattern before the table is read
import types
from collections.abc import Sequence
from typing import cast

from pyct.core.entry.recorded import MOST_VALUE
from pyct.core.foundation.branch import Callee, GoingIn

_type, _id = type, id
# a class's module and qualified name, read as `type` keeps them, past any metaclass's lookup
TYPE_MODULE = type.__dict__["__module__"].__get__
TYPE_QUALNAME = type.__dict__["__qualname__"].__get__
# the methods written in C that a class holds, which name the class they belong to
DESCRIPTORS = frozenset(
    {types.MethodDescriptorType, types.WrapperDescriptorType, types.ClassMethodDescriptorType}
)
_LRU_WRAPPER = functools._lru_cache_wrapper  # pyrefly: ignore[missing-attribute]
# each type's reducer and its code as pyct found them, by the type's id, the type kept beside it
_REDUCERS = {
    id(kind): (kind, reducer, reducer.__code__)
    for kind, reducer in copyreg.dispatch_table.items()
    if type(reducer) is types.FunctionType
}


class _UnwritableError(Exception):
    """A value or a callee pyct cannot write down."""


class _Writing:
    """One value's text, and what is left of the characters it may come to."""

    __slots__ = ("left",)

    def __init__(self) -> None:
        self.left = MOST_VALUE

    def of(self, value: object) -> str:
        """The text of plain data, or of an enum member that is an int or a str."""
        kind = _type(value)
        # by identity, as comparing or hashing a type would run a metaclass's own methods
        if value is None or kind is bool or kind is int or kind is float:
            return self._counted(repr(value))
        if kind is str or kind is bytes:
            self._count(len(value))  # pyrefly: ignore[bad-argument-type]
            return self._counted(repr(value))
        if kind is list or kind is tuple or kind is set or kind is frozenset:
            return self._items(value, kind)
        if kind is dict:
            self._count(1)
            pairs = value.items()  # pyrefly: ignore[missing-attribute]
            return "{" + ", ".join(f"{self.of(k)}: {self.of(v)}" for k, v in pairs) + "}"
        return self._member(value, kind)

    def _items(self, value: object, kind: type) -> str:
        self._count(1)
        texts = [self.of(item) for item in value]  # pyrefly: ignore[not-iterable]
        if kind is list:
            return f"[{', '.join(texts)}]"
        if kind is tuple:
            return f"({texts[0]},)" if len(texts) == 1 else f"({', '.join(texts)})"
        # sorted: a set's order differs from one process to the next
        held = "{" + ", ".join(sorted(texts)) + "}" if texts else ""
        if kind is frozenset:
            return f"frozenset({held})"
        return held or "set()"

    def _member(self, value: object, kind: type) -> str:
        if _type(kind) is not enum.EnumType:
            raise _UnwritableError
        base = next((each for each in (int, str) if issubclass(kind, each)), None)
        if base is None:
            raise _UnwritableError
        held = int.__int__(value) if base is int else str.__str__(value)  # pyrefly: ignore[bad-argument-type]
        return f"{_class_name(kind)}({self.of(held)})"

    def _count(self, characters: int) -> None:
        self.left -= characters
        if self.left < 0:
            raise _UnwritableError

    def _counted(self, text: str) -> str:
        self._count(len(text))
        return text


def fixed_text(value: object) -> str | None:
    """A fixed argument as a call's name writes it, or None when pyct cannot write it down."""
    with contextlib.suppress(Exception):
        found = _REDUCERS.get(_id(_type(value)))
        return _Writing().of(value) if found is None else _reduced(value, *found[1:])
    return None


def _reduced(value: object, reducer: types.FunctionType, code: types.CodeType) -> str:
    """The call `copyreg` gives to make ``value`` again, when it takes only plain data."""
    if reducer.__code__ is not code:
        raise _UnwritableError
    made = reducer(value)
    if _type(made) is not tuple or len(made) != 2 or _type(made[1]) is not tuple:
        raise _UnwritableError
    function, args = made
    writing = _Writing()
    return f"{_made_by(function)}({', '.join(writing.of(each) for each in args)})"


def _made_by(function: object) -> str:
    """The module and qualified name of what a reducer calls, a function or a class."""
    kind = _type(function)
    if issubclass(kind, type):
        return _class_name(function)
    if kind is not types.FunctionType and kind is not types.BuiltinFunctionType:
        raise _UnwritableError
    return _named(function.__module__, function.__qualname__)  # pyrefly: ignore[missing-attribute]


def _class_name(kind: object) -> str:
    return _named(TYPE_MODULE(kind), TYPE_QUALNAME(kind))


def _named(module: object, qualname: object) -> str:
    """A module and qualified name as one name; none for one made inside a function, or a
    lambda, as several share it."""
    if _type(module) is not str or _type(qualname) is not str:
        raise _UnwritableError
    if "<" in cast(str, qualname):
        raise _UnwritableError
    return f"{module}.{qualname}"


def _function_name(callee: object, found: Callee) -> str:
    """The function a call's name starts with. Only a function, a method or a class has one: a
    partial or a callable object is told apart by what it holds, which its type's name leaves
    out. A `functools.lru_cache` wrapper is named by the function it caches."""
    target = callee.__func__ if _type(callee) is types.MethodType else callee  # pyrefly: ignore[missing-attribute]
    kind = _type(target)
    if kind is _LRU_WRAPPER:
        held = dict.get(target.__dict__, "__wrapped__")  # pyrefly: ignore[missing-attribute]
        if _type(held) is not types.FunctionType:
            raise _UnwritableError
        return _named(held.__module__, held.__qualname__)  # pyrefly: ignore[missing-attribute]
    plain = kind is types.FunctionType or kind in DESCRIPTORS
    if not plain and not issubclass(kind, (types.BuiltinFunctionType, type)):
        raise _UnwritableError
    return _named(found.module, found.qualname)


def _owner_class(callee: object, function: str) -> list[str]:
    """The class a class method was read off, when it is not the class its name says, as a
    subclass's is not; none for any other callee."""
    bound = (types.MethodType, types.BuiltinFunctionType)
    if not issubclass(_type(callee), bound):
        return []
    owner = callee.__self__  # pyrefly: ignore[missing-attribute]
    if not issubclass(_type(owner), type):
        return []
    named = _class_name(owner)
    return [] if function.rpartition(".")[0] == named else [named]


def function_name(callee: object, found: Callee) -> str | None:
    """The function the name of a call of ``callee``, found as ``found``, starts with, or None
    when it has none."""
    with contextlib.suppress(Exception):
        return _function_name(callee, found)
    return None


def _in_name_order(count: int, keywords: Sequence[str]) -> list[tuple[str | None, int]]:
    """The places of a call's ``count`` arguments, the last ones passed by ``keywords``, in the
    order its name writes them, each with its keyword."""
    first = count - len(keywords)
    by_position: list[tuple[str | None, int]] = [(None, at) for at in range(first)]
    return by_position + sorted(zip(keywords, range(first, count), strict=True))


def tracked_places(
    parts: Sequence[GoingIn | str | None], keywords: Sequence[str]
) -> tuple[int, ...]:
    """The places of a call's tracked arguments, in the order of its name's ``_``."""
    ordered = _in_name_order(len(parts), keywords)
    return tuple(at for _, at in ordered if _type(parts[at]) is GoingIn)


def named_call(
    callee: object,
    found: Callee,
    parts: Sequence[GoingIn | str | None],
    keywords: Sequence[str],
) -> tuple[str, tuple[GoingIn, ...]] | None:
    """The name of a call of ``callee``, found as ``found``, whose arguments are ``parts``, a
    receiver first and the last ones passed by ``keywords``, each a tracked value going in or a
    fixed argument's text; and the tracked values in the order of the name's ``_``. None when
    pyct cannot write the call down."""
    with contextlib.suppress(Exception):
        function = _function_name(callee, found)
        if any(part is None for part in parts):
            return None
        texts, values = _owner_class(callee, function), []
        for keyword, at in _in_name_order(len(parts), keywords):
            part = parts[at]
            if _type(part) is GoingIn:
                taken = f"arg{len(values) + 1}"
                held = cast(GoingIn, part)
                values.append(dataclasses.replace(held, name=taken, keyword=keyword))
                part = "_"
            text = cast(str, part)
            texts.append(text if keyword is None else f"{keyword}={text}")
        name = f"{function}({', '.join(texts)})"
        return (name, tuple(values)) if len(name) < MOST_VALUE else None
    return None
