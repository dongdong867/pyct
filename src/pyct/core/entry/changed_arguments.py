"""The tracked lists and dicts a watched call is given, each checked against its shadow once the
call answers (`pyct.core.entry.watch`).

A value the call is given has three counts, each with one function here:

- its place, in `Downgrade.changed`: the callee's receiver at 0, when its callee has one, then
  each argument from 1 as the call writes it, a constant left out since the call passes it as
  written (`pyct.intercept.watch`);
- its position among the values the watch wrote, a receiver first, where an argument comes at
  its place less ``first``, the place of the first value (`position`);
- its number in a line, counted from 1 with a receiver as 1 (`argument_number`).

A list or dict that no longer matches its shadow turns plain, and, unless a version in use
stood for the call (`pyct.core.entry.calls_in_use`), the call records one downgrade at its site
(`record`). A change pyct follows inside the call leaves the shadow as it is and names nothing.
"""

from __future__ import annotations

import contextlib
import types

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


def follows(callee: object) -> bool:
    """Whether ``callee`` is a method of a tracked list or dict, which keeps its shadow up to date
    itself, so that the call has no change to find."""
    return _type(callee) is types.MethodType and _issubclass(
        _type(callee.__self__),  # pyrefly: ignore[missing-attribute]
        _FOLLOWED,
    )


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


def position(place: int, first: int) -> int:
    """The position among the watch's values of the value at ``place``, ``first`` being the place
    of the first value, 0 with a receiver and 1 without."""
    return place - first


def argument_number(at: int) -> int:
    """The number a line gives the value at position ``at`` among the call's values."""
    return at + 1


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
    """Whether the form still describes the list or dict, which turns it plain when it does not;
    one already plain changed nothing pyct follows."""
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
