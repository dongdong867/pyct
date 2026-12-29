"""A watched call that changes a tracked list it was given names the change at the call."""

import bisect
import heapq
import sys

import pytest

from pyct.core.dicts.dict_state import DictState
from pyct.core.entry import changed_arguments, watch
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation.branch import Downgrade, SinkItem
from pyct.core.lists.list_state import ListState
from pyct.core.lists.lists import ConcolicList


@pytest.fixture(autouse=True)
def no_call_open() -> None:
    watch.forget()


def downgrades(sink: list[SinkItem]) -> list[Downgrade]:
    return [item for item in sink if isinstance(item, Downgrade)]


def test_a_change_to_an_empty_list_is_named_at_the_call() -> None:
    # Given an empty tracked list
    sink: list[SinkItem] = []
    items = ConcolicList.made([], "items", sink)

    # When a call pyct does not follow fills it
    line = sys._getframe().f_lineno + 1
    answer(called(heapq.heappush)(given(items), given(5)), "heapq.heappush")

    # Then the call records one downgrade at its line, named by its callee, with the place of the
    # list it changed, and the list is plain
    [lost] = downgrades(sink)
    assert (lost.name, lost.site.line, lost.changed) == ("heappush", line, (1,))
    assert items.expression is None


def filled(first: int, items: list[int], last: int, more: list[int]) -> None:
    """A Python function outside the target's package, which adds to both of its lists."""
    # through the base type, as code written in C does, so pyct follows neither change
    list.append(items, first)
    list.append(more, last)


def test_a_changed_list_is_named_by_its_place_with_the_constants_counted() -> None:
    # Given two tracked lists, each after a constant in the call
    sink: list[SinkItem] = []
    items = ConcolicList.made([], "items", sink)
    more = ConcolicList.made([], "more", sink)

    # When the watched call `filled(5, items, 7, more)` fills both, its constants handed to the
    # watch by place
    constants = ((1, 5), (3, 7))
    answer(called(filled, constants)(5, given(items), 7, given(more)), "filled")

    # Then the call names the arguments as written, the second and the fourth
    [lost] = downgrades(sink)
    assert lost.changed == (2, 4)


def test_a_change_pyct_follows_inside_the_call_names_nothing() -> None:
    # Given a tracked list
    sink: list[SinkItem] = []
    items = ConcolicList.made([3, 9], "items", sink)

    # When a call pyct does not follow changes it through the list's own `insert`
    answer(called(bisect.insort)(given(items), given(5)), "bisect.insort")

    # Then the call names no change, and the list stays tracked
    assert [lost for lost in downgrades(sink) if lost.changed] == []
    assert items.expression is not None
    assert list(items) == [3, 5, 9]


def test_a_call_of_the_list_s_own_method_does_not_check_the_list_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a tracked list, and a count of the checks of a list against its form after a call
    sink: list[SinkItem] = []
    items = ConcolicList.made([3, 9], "items", sink)
    checked: list[object] = []
    current = changed_arguments._current

    def counted(container: ListState | DictState) -> bool:
        checked.append(container)
        return current(container)

    monkeypatch.setattr(changed_arguments, "_current", counted)

    # When the target calls the list's own `append`, which keeps the form up to date itself
    answer(called(items.append)(given(5)), "append")

    # Then the call checks none, and the list stays tracked
    assert checked == []
    assert items.expression is not None
