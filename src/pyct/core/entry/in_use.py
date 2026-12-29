"""The versions in use, which an upper layer fills, and what every version in use shares: the
answer's name, the answers a version can stand for and the items of a tuple or list among them,
the copy of a list or dict going in that a version reads, and the marks on the forks a version's
values reach.

An upper layer puts each called function's version in use in
`VERSIONS_IN_USE`, by the function's module and qualified name, before an
input starts; `pyct.core.entry.calls_in_use` reads it then. While a version
runs (`USING.forming`), each fork it records names it, and a fork of the
input whose condition holds the term of a value a version gave there names
that version (`summed`), so that an input aimed at one says a version gave
it. A term a version gave from another version's value names both. A
version value whose term is a bare name, a parameter handed back as it is,
has no term of its own, and the forks that read it do not name it. `start`
and `forget` clear what the marks know for each input.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import cast

from pyct.core.dicts.dicts import ConcolicDict
from pyct.core.entry.plain_copy import plain_copy
from pyct.core.foundation.branch import Branch, Expression
from pyct.core.lists.lists import ConcolicList
from pyct.core.numbers.ints import ConcolicInt

# the name a loss run gives the answer of the call
ANSWER = "answer"
# the types a version's answer, or each item of a tuple or list it answers, may be
ANSWER_TYPES = (int, float, str, bool)


def stands_for(answer: object) -> bool:
    """Whether a version can stand for a call's answer: one whose type is exactly one of
    `ANSWER_TYPES`, or a tuple or list, exactly, whose items' types each are."""
    kind = type(answer)
    if kind in ANSWER_TYPES:
        return True
    if kind is not list and kind is not tuple:
        return False
    return all(type(item) in ANSWER_TYPES for item in cast("list[object]", answer))


# Python's own, read while the target's call runs
_id, _next, _type = id, next, type
# a type's name as `type` keeps it, past any metaclass's lookup
_NAME_OF = type.__dict__["__name__"].__get__


def answer_kind(answer: object) -> str:
    """An answer a version cannot stand for (`stands_for`), in plain words, such as ``None``,
    ``a dict`` or ``a list that holds None``."""
    kind = _type(answer)
    if kind is list or kind is tuple:
        items = cast("list[object]", answer)
        # by identity: comparing types would run a metaclass's `__eq__`
        kinds = tuple(map(_id, ANSWER_TYPES))
        held = _next(item for item in items if _id(_type(item)) not in kinds)
        return f"a {kind.__name__} that holds {_kind_of(held)}"
    return _kind_of(answer)


def _kind_of(value: object) -> str:
    return "None" if value is None else f"a {_NAME_OF(_type(value))}"


def answer_items(answer: object) -> list[object]:
    """The items of a tuple or list answer, a subclass's included, read through its base type so
    that reading them records no fork; none for any other answer."""
    kind = type(answer)
    if issubclass(kind, list):
        return list(list.__iter__(cast("list[object]", answer)))
    if issubclass(kind, tuple):
        return list(tuple.__iter__(cast("tuple[object, ...]", answer)))
    return []


def changed_parts(value: object) -> list[list[object]]:
    """The parts of a list or dict a call changed, a subclass's included, each read through its
    base type so that reading it records no fork: a list's items as one part, a dict's keys and
    then its values; none for any other value."""
    kind = type(value)
    if issubclass(kind, dict):
        pairs = cast("dict[object, object]", value)
        return [list(dict.keys(pairs)), list(dict.values(pairs))]
    return [answer_items(value)] if issubclass(kind, list) else []


def changed_items(value: object) -> list[object]:
    """The items of a list or dict a call changed, a dict's keys and values both."""
    return [item for part in changed_parts(value) for item in part]


@dataclass(frozen=True)
class VersionInUse:
    """A called function's version in use (`pyct.core.entry.calls_in_use`): the call that takes
    the values going in as `as_passed` splits them, a method's receiver first, and gives the
    version's answer."""

    version: Callable[..., object]


def as_passed(
    values: Sequence[object], keywords: Sequence[str]
) -> tuple[Sequence[object], dict[str, object]]:
    """The values going in as a version takes them: those by position, and, by name, the last
    ones, one for each of ``keywords``, which the call passed by keyword."""
    first = len(values) - len(keywords)
    return values[:first], dict(zip(keywords, values[first:], strict=True))


class VersionTimeLimitError(Exception):
    """A call of a version ran past its time limit, raised by the time check pyct writes into the
    version; a version raises only built-in exceptions, so this one is never its own."""


# the seconds each call of a version may take
VERSION_SECONDS = 0.5

# the versions in use, by the module and qualified name of each one's function, or by a call's
# name for a call that answered None or an object, which an upper layer fills
VERSIONS_IN_USE: dict[str, VersionInUse] = {}


class _Using:
    """The live input's marks: the version running, and what `summed` knows of the input's
    terms."""

    __slots__ = ("clean", "forming", "given", "reads")

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        # the called function whose version is running, by its module and qualified name
        self.forming: str | None = None
        # each term of a value a version gave in the input, by its id, with the names of the
        # versions that gave it, the term kept so that its id stays its own
        self.given: dict[int, tuple[list[Expression], frozenset[str]]] = {}
        # each part of a term known to be or to hold a term in `given`, by its id, with the names
        # of every version whose term it is or holds, the part kept so that its id stays its own
        self.reads: dict[int, tuple[list[Expression], frozenset[str]]] = {}
        # the ids of the parts known to hold none, each reachable from a fork the input keeps
        self.clean: set[int] = set()


USING = _Using()


def start() -> None:
    """An input goes live: no fork reads a value a version gave yet."""
    USING.clear()


def forget() -> None:
    """The live input ends: what the marks knew of it goes."""
    USING.clear()


def gave(name: str, values: Iterable[object]) -> None:
    """Keep the term of each tracked value the version of ``name`` gave, for `summed`. A walk
    keeps every part it reached with the names it found, so a part can hold a term kept now only
    when that term was itself walked, as when the version hands back a term it was given; only
    then is no part known any more."""
    using = USING
    walked = False
    for each in values:
        term = _term(each)
        if not isinstance(term, list):
            continue
        key = id(term)
        before = using.given.get(key, (term, frozenset()))[1]
        using.given[key] = (term, before | {name})
        walked = walked or (name not in before and _walked(term, using))
    if walked:
        using.reads.clear()
        using.clean.clear()


def _term(value: object) -> Expression:
    return cast(ConcolicInt, value).expression


def summed(fork: Branch) -> Branch:
    """The fork, naming the version running, so that it recorded the fork, and each version whose
    term its condition is or holds, as the very list; else the fork itself. A part walked is not
    walked again in the input, unless a later version hands back a term it was given that is
    such a part."""
    using = USING
    if using.forming is None and not using.given:
        return fork
    names = _versions_read(fork.expression, using) if using.given else frozenset()
    if using.forming is not None:
        names |= {using.forming}
    return dataclasses.replace(fork, versions=names) if names else fork


def _versions_read(expression: Expression, using: _Using) -> frozenset[str]:
    """The names of the versions whose terms the expression is or holds. Each part walked joins
    ``using.reads`` with the names it holds, or ``using.clean`` when it holds none."""
    if not isinstance(expression, list):
        return frozenset()
    for part in _unwalked(expression, using):
        names = using.given.get(id(part), (part, frozenset()))[1].union(
            *(using.reads[id(each)][1] for each in part if _is_read(each, using))
        )
        if names:
            using.reads[id(part)] = (part, names)
        else:
            using.clean.add(id(part))
    return using.reads.get(id(expression), (expression, frozenset()))[1]


def _is_read(part: Expression, using: _Using) -> bool:
    return isinstance(part, list) and id(part) in using.reads


def _unwalked(expression: list[Expression], using: _Using) -> list[list[Expression]]:
    """The parts of the expression no walk has reached, each once and after its inner parts."""
    order: list[list[Expression]] = []
    seen: set[int] = set()
    pending = [(expression, False)]
    while pending:
        part, expanded = pending.pop()
        if expanded:
            order.append(part)
        elif not _walked(part, using) and id(part) not in seen:
            seen.add(id(part))
            pending.append((part, True))
            pending.extend((each, False) for each in part if isinstance(each, list))
    return order


def _walked(part: list[Expression], using: _Using) -> bool:
    return id(part) in using.reads or id(part) in using.clean


def as_it_went_in(value: object) -> object:
    """A list or dict going in as a copy of the list or dict itself, one level deep, taken each time
    a watched call of a function with a version in use is given it: a call that adds, removes
    or replaces its items leaves the copy as it went in. A tracked one's copy is tracked by the
    same form and records no fork. One with no form, or whose length is not the one pyct last
    saw, gets a plain copy (`plain_copy`), which runs none of the methods the target wrote for
    its containers, nor a hash or equality it wrote for its keys, records nothing unless a
    standard-library hash runs a key's own methods, and leaves the target's own as it is. A
    tracked copy costs about 4 microseconds for a list of 100 items and 30 for 1,000. A plain
    copy's cost grows with every item it reaches through lists, tuples, dicts, sets and
    frozensets: about 9 for a list of 100 ints and 85 for 1,000, about 1 more for each tuple or
    list it holds and 2.5 for each dict of three keys, as 1,300 for a heap of 1,000 tuples, and
    400 for a list that holds one list of 10,000 plain ints. Any other value as it is."""
    kind = type(value)
    if kind is ConcolicList:
        items = cast(ConcolicList, value)
        current = items.expression is not None and items.length() == len(items.shadow)
        return copy.copy(items) if current else plain_copy(items)
    if kind is ConcolicDict:
        pairs = cast(ConcolicDict, value)
        current = pairs.expression is not None and pairs.size() == len(pairs.shadow)
        return copy.copy(pairs) if current else plain_copy(pairs)
    if kind is list or kind is dict:
        return copy.copy(value)
    return value
