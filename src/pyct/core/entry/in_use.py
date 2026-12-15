"""The versions in use, which an upper layer fills, and what every version in use shares: the
answer's name, the answers a version can stand for and the items of a tuple or list among them,
the copy of a list or dict going in that a version reads, and the marks on the forks a version's
values reach.

An upper layer puts each called function's version in use in
`VERSIONS_IN_USE`, by the function's module and qualified name, before an
input starts; `pyct.core.entry.calls_in_use` reads it then. While a version
runs (`USING.forming`), each fork it records is marked ``summary``, and so
is a later fork of the input whose condition holds the term of a value a
version gave there (`summed`), so that an input aimed at one says the
version gave it. A version value whose term is a bare name, a parameter
handed back as it is, has no term of its own, and the forks that read it
are not marked. `start` and `forget` clear what the marks know for each
input.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Iterable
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


def answer_kind(answer: object) -> str:
    """An answer a version cannot stand for (`stands_for`), in plain words, such as ``None``,
    ``a dict`` or ``a list that holds None``."""
    kind = type(answer)
    if kind is list or kind is tuple:
        items = cast("list[object]", answer)
        held = next(item for item in items if type(item) not in ANSWER_TYPES)
        return f"a {kind.__name__} that holds {_kind_of(held)}"
    return _kind_of(answer)


def _kind_of(value: object) -> str:
    return "None" if value is None else f"a {type(value).__name__}"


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
    the values going in by position, a method's receiver first, and gives the version's answer."""

    version: Callable[..., object]


class VersionTimeLimitError(Exception):
    """A call of a version ran past its time limit, raised by the time check pyct writes into the
    version; a version raises only built-in exceptions, so this one is never its own."""


# the seconds each call of a version may take
VERSION_SECONDS = 0.5

# the versions in use, by the module and qualified name of each one's function, which an upper
# layer fills
VERSIONS_IN_USE: dict[str, VersionInUse] = {}


class _Using:
    """The live input's marks: whether a version is running, and what `summed` knows of the
    input's terms."""

    __slots__ = ("clean", "forming", "reads")

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.forming = False
        # each part of a term known to be or to hold the term of a value a version gave in the
        # input, by its id, the part kept so that its id stays its own
        self.reads: dict[int, list[Expression]] = {}
        # the ids of the parts known to hold none, each reachable from a fork the input keeps
        self.clean: set[int] = set()


USING = _Using()


def start() -> None:
    """An input goes live: no fork reads a value a version gave yet."""
    USING.clear()


def forget() -> None:
    """The live input ends: what the marks knew of it goes."""
    USING.clear()


def gave(values: Iterable[object]) -> None:
    """Keep the term of each tracked value a version gave, for `summed`. A walk that finds no term
    adds every part it reached to the clean parts, so a clean part can hold a term kept now only
    when that term is itself clean, as when the version hands back a term it was given; only
    then is no part known clean any more."""
    terms = [term for each in values if isinstance(term := _term(each), list)]
    USING.reads.update((id(term), term) for term in terms)
    if any(id(term) in USING.clean for term in terms):
        USING.clean.clear()


def _term(value: object) -> Expression:
    return cast(ConcolicInt, value).expression


def summed(fork: Branch) -> Branch:
    """The fork, marked ``summary`` when a version is running, so that it recorded the fork, or
    when its condition holds, as the very list, the term of a value a version gave in the
    input; else the fork itself. A part found to hold no such term is not walked again in the
    input, unless a later version hands back a term it was given that is such a part."""
    reads = USING.reads
    if not USING.forming and not reads:
        return fork
    if USING.forming or _reads_a_version(fork.expression, reads, USING.clean):
        return dataclasses.replace(fork, summary=True)
    return fork


def _reads_a_version(
    expression: Expression, reads: dict[int, list[Expression]], clean: set[int]
) -> bool:
    """Whether the expression is or holds a part ``reads`` keeps; a part found to hold one is kept
    too, and the parts of an expression found to hold none join ``clean``."""
    if not isinstance(expression, list):
        return False
    seen: set[int] = set()
    pending: list[list[Expression]] = [expression]
    while pending:
        part = pending.pop()
        key = id(part)
        if key in reads:
            reads[id(expression)] = expression
            return True
        if key in clean or key in seen:
            continue
        seen.add(key)
        pending.extend(each for each in part if isinstance(each, list))
    clean.update(seen)
    return False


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
