"""The tracked lists and dicts a watched call is given, each checked against its shadow once the
call answers (`pyct.core.entry.watch`).

A list or dict with a form is noted by its place among the values the watch is given: the
callee's receiver at 0, when its callee is a bound method or a method written in C that belongs
to an object, then each argument from 1, in the order the call writes them. A constant argument
is never given, since the call passes it as written (`pyct.intercept.watch`), so it takes no
place. Once the call answers, each is compared with its shadow, the items as pyct last saw them,
by its length and by the identity of the item at each position, or of the value under each key
the shadow holds, read through the base type's own methods so nothing is recorded. A change pyct
follows inside the call, through the list's or dict's own methods, keeps the shadow as it is
and names nothing. One that differs turns plain (`changed`), and, unless a version in use stood
for the call (`pyct.core.entry.calls_in_use`), the call records one downgrade at its site, named
by its callee's qualified name after the last dot, with the place of each argument it changed, in
the sink of the first (`record`).
"""

from __future__ import annotations

import contextlib

from pyct.core.dicts.dict_state import DictState
from pyct.core.entry.losses import callee_of
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import Downgrade, caller_site
from pyct.core.lists.list_state import ListState

# the tracked containers a call can change without their own methods
_FOLLOWED = (ListState, DictState)
_issubclass, _type = issubclass, type

# each list or dict a call was given, by its place
type Noted = list[tuple[int, ListState | DictState]]


def noted(held: Noted | None, place: int, value: object) -> Noted | None:
    """``held`` with ``value`` added at ``place`` when it is a tracked list or dict with a form,
    a list made for it when ``held`` is None."""
    if not _issubclass(_type(value), _FOLLOWED):
        return held
    container: ListState | DictState = value  # pyrefly: ignore[bad-assignment]
    if container.expression is None:
        return held
    kept = [] if held is None else held
    kept.append((place, container))
    return kept


def changed(held: Noted) -> Noted:
    """Each noted list or dict the call changed, by its place, each turned plain."""
    return [(place, container) for place, container in held if not _current(container)]


def record(changed: Noted, callee: object, written: str) -> None:
    """Record the change at the call's site, named by its callee, or by the name the call writes
    when its callee cannot be read."""
    places = tuple(place for place, _ in changed)
    lost = Downgrade(name=_named(callee, written), site=caller_site(), changed=places)
    escapes.lost(changed[0][1].sink, lost)


def _current(container: ListState | DictState) -> bool:
    """Whether the form still describes the list or dict at every position or key, which turns
    it plain when it does not. One already plain changed nothing pyct follows."""
    if container.expression is None:
        return True
    if isinstance(container, ListState):
        return container.current(*range(container.length()))
    return container.current(*container.shadow)


def _named(callee: object, written: str) -> str:
    """The callee's qualified name after its last dot, such as ``heappush`` or ``update``."""
    with contextlib.suppress(Exception):
        found = callee_of(callee)
        if found is not None:
            return found.qualname.rsplit(".", 1)[-1]
    return written.rsplit(".", 1)[-1]
