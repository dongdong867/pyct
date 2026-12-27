"""Whether an answer that is not plain data may still give a tracked value back, which a watched
call's loss is judged by (`pyct.core.entry.watch`).

The check reads the answer and what it holds, at any depth, up to `MOST_PARTS` parts in all,
each object once: the items of a list, tuple, set, frozenset, dict or deque, a dict's keys and
values both, the values of its instance ``__dict__`` and of the slots a class's ``__slots__``
made, and an exception's ``args`` and members, as ``OSError.filename``. Its cause, context and
traceback are not followed. Each is read through the reader Python's own base type has,
so no code of the target's runs: no property, ``__getattr__``, ``__iter__``, ``==`` or ``repr``.

A tracked value found means the answer carries it. It cannot tell, and answers that the answer
may carry the value, past `MOST_PARTS` parts, and at a part that keeps what it gives out of this
reach: an iterator, an awaitable, a callable, a class included, a slice, an iterable whose
``__iter__`` is written in C and is no container named above, and anything whose reading raises.
The members a class written in C defines are read for an exception alone, so
``re.Match.string`` is not.
"""

from __future__ import annotations

import collections
import contextlib
import types
from typing import Any

from pyct.core.entry.bases import TRACKED_CLASSES

# Python's own, which the check reads while the target's call runs
_any, _id, _issubclass, _len, _list, _next, _set = any, id, issubclass, len, list, next, set
_dict, _slice, _type = dict, slice, type
_AttributeError, _BaseException, _Exception = AttributeError, BaseException, Exception
# the most parts read of one answer
MOST_PARTS = 64
# the containers whose items are read, each through its own base type
_CONTAINERS = (list, tuple, set, frozenset, dict, collections.deque)
# the types whose C `__iter__` gives only their own data
_DATA = (str, bytes)
# what a class defines when it gives out values it keeps to itself
_HIDING = ("__next__", "__anext__", "__await__", "__call__")
_ITERATING = ("__iter__", "__aiter__")
# a class's order and its own namespace, read as `type` keeps them, past any metaclass's lookup
MRO_OF = type.__dict__["__mro__"].__get__
NAMESPACE_OF = type.__dict__["__dict__"].__get__
_ARGS_OF = vars(BaseException)["args"].__get__
# each tracked class by identity, so that asking runs no metaclass's `__hash__`
_TRACKED = frozenset(map(id, TRACKED_CLASSES))
# the descriptors Python makes for an instance's ``__dict__``
_DICT_READERS = (types.GetSetDescriptorType, types.MemberDescriptorType)


def may_carry(answer: object) -> bool:
    """Whether ``answer`` may give a tracked value back, or the check cannot tell."""
    with contextlib.suppress(_Exception):
        return _reads_as_carrying(answer)
    return True


def _reads_as_carrying(answer: object) -> bool:
    """Whether reading the answer and what it holds finds a tracked value, or a part the check
    cannot read, or more than `MOST_PARTS` parts."""
    pending, read, parts = [answer], _set(), 0
    while pending:
        each = pending.pop()
        if _id(each) in read:
            continue
        read.add(_id(each))
        if _tracked(each) or _hides(_type(each)):
            return True
        items, attributes = _items(each), _attributes(each)
        if items is None or attributes is None:
            return True
        parts += _len(items) + _len(attributes)
        if parts > MOST_PARTS:
            return True
        pending += items
        pending += attributes
    return False


def _tracked(value: object) -> bool:
    """Whether a value is one of pyct's tracked values."""
    return _id(_type(value)) in _TRACKED


def _hides(kind: type) -> bool:
    """Whether a ``kind`` gives out values the check cannot read."""
    if kind is _slice or _any(_defined(kind, name) is not None for name in _HIDING):
        return True
    if _issubclass(kind, (*_CONTAINERS, *_DATA)):
        return False
    # an `__iter__` written in Python reads what its instance holds, which the check reads
    iterating = (_defined(kind, name) for name in _ITERATING)
    return _any(
        found is not None and _type(found[0]) is not types.FunctionType for found in iterating
    )


def _defined(kind: type, name: str) -> tuple[object] | None:
    """What the nearest class in ``kind``'s order holds as ``name``, in a tuple, else None."""
    for owner in MRO_OF(kind):
        held = NAMESPACE_OF(owner)
        if name in held:
            return (held[name],)
    return None


def _items(value: object) -> list[object] | None:
    """A container's items, a dict's keys then values, none for any other value; None for one
    that holds more than `MOST_PARTS`."""
    kind = _type(value)
    base: Any = _next((each for each in _CONTAINERS if _issubclass(kind, each)), None)
    if base is None:
        return []
    if base.__len__(value) > MOST_PARTS:
        return None
    if base is _dict:
        return [*_dict.keys(value), *_dict.values(value)]  # pyrefly: ignore[bad-argument-type]
    return _list(base.__iter__(value))


def _attributes(value: object) -> list[object] | None:
    """An instance's attribute and slot values, and an exception's ``args`` and members; None
    past `MOST_PARTS`, or when its ``__dict__`` is not one Python made."""
    found: list[object] = []
    order = MRO_OF(_type(value))
    holding = _next((each for each in order if "__dict__" in NAMESPACE_OF(each)), None)
    if holding is not None:
        reader = NAMESPACE_OF(holding)["__dict__"]
        held = reader.__get__(value) if _issubclass(_type(reader), _DICT_READERS) else None
        if held is None or _type(held) is not _dict or _len(held) > MOST_PARTS:
            return None
        found += _dict.values(held)
    raised = _issubclass(_type(value), _BaseException)
    for owner in order:
        found += _members(value, owner, every=raised)
    if raised:
        found += _ARGS_OF(value)
    return found if _len(found) <= MOST_PARTS else None


def _members(value: object, owner: type, *, every: bool) -> list[object]:
    """The values ``value`` has set of the slots ``owner``'s ``__slots__`` made, or with
    ``every`` of each member ``owner`` defines, those of a class written in C among them."""
    namespace = NAMESPACE_OF(owner)
    found: list[object] = []
    if not every and "__slots__" not in namespace:
        return found
    for slot in namespace.values():
        if _type(slot) is types.MemberDescriptorType and slot.__objclass__ is owner:
            with contextlib.suppress(_AttributeError):
                found.append(slot.__get__(value))
    return found
