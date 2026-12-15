"""A version in use at a watched call that changes a tracked list or dict it was given: on a match
the target's own list or dict holds the real items, each tracked with the term of the version's
item at its place, and a version that fails drops and leaves the change named at the call."""

import contextlib
import heapq
from collections.abc import Callable, Iterator

import pytest

from pyct.core.dicts.dicts import ConcolicDict
from pyct.core.entry import in_use, losses, watch
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import Downgrade, DropReason, LossRun, SinkItem, VersionDrop
from pyct.core.lists.lists import ConcolicList
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr

type Version = Callable[..., object]


@pytest.fixture(autouse=True)
def no_call_open() -> None:
    watch.forget()


@contextlib.contextmanager
def using(name: str, version: Version) -> Iterator[list[SinkItem]]:
    """A live input whose call runs alone, ``version`` in use for the function ``name``, whose sink
    is the list yielded."""
    VERSIONS_IN_USE[name] = VersionInUse(version)
    sink: list[SinkItem] = []
    in_use.start()
    losses.start(sink, alone=True)
    try:
        yield sink
    finally:
        losses.forget()
        in_use.forget()
        escapes.forget()
        VERSIONS_IN_USE.clear()


def terms(pairs: dict[object, object]) -> list[tuple[object, object, object, object]]:
    """Each key and value of a dict, read through dict's own methods, with its term or None."""
    return [
        (key, getattr(key, "expression", None), value, getattr(value, "expression", None))
        for key, value in dict.items(pairs)
    ]


def test_a_version_tracks_a_changed_dict_s_keys_and_values() -> None:
    # Given a tracked dict, and a version of `dict.update` that stores its pair under a key with a
    # term of its own, as the real call stores it
    def updated(pairs: dict[object, object], other: dict[object, object]) -> object:
        for each in dict.values(other):
            dict.__setitem__(pairs, key, each)
        return None

    with using("builtins.dict.update", updated) as sink:
        key = ConcolicStr.made("k", expression="key", sink=sink)
        a = ConcolicInt.made(1, expression=["[]", "d", "a"], sink=sink)
        d = ConcolicDict.made({"a": a}, "d", sink)
        n = ConcolicInt.made(7, expression="n", sink=sink)

        # When the target calls `dict.update`, which pyct does not follow, on it
        answer(called(dict.update)(given(d), given({"k": n})), "dict.update")

    # Then the target's own dict holds the real pairs, each key and value tracked with the term of
    # the version's at its place, and no change or drop is recorded
    assert terms(d) == [("a", None, 1, ["[]", "d", "a"]), ("k", "key", 7, "n")]
    assert [item for item in sink if isinstance(item, Downgrade) and item.changed] == []
    assert [item for item in sink if type(item) is VersionDrop] == []


def test_a_version_that_raises_on_a_changing_call_is_dropped_and_names_the_change() -> None:
    # Given a tracked list, and a version of `heappush` that raises
    def raising(heap: list[object], item: object) -> object:
        raise ValueError

    with using("_heapq.heappush", raising) as sink:
        items = ConcolicList.made([ConcolicInt.made(3, ["[]", "items", 0], sink)], "items", sink)
        n = ConcolicInt.made(1, expression="n", sink=sink)

        # When the target calls `heapq.heappush` on it
        answer(called(heapq.heappush)(given(items), given(n)), "heapq.heappush")

    # Then the version is dropped as raised, the list is plain with the real items, and the call
    # records the change of argument 1
    [drop] = [item for item in sink if type(item) is VersionDrop]
    assert (drop.name, drop.reason, drop.got) == (
        "_heapq.heappush",
        DropReason.RAISED,
        "ValueError",
    )
    assert items.expression is None
    assert [(each, getattr(each, "expression", None)) for each in list.copy(items)] == [
        (1, None),
        (3, None),
    ]
    [change] = [item for item in sink if isinstance(item, Downgrade) and item.changed]
    assert (change.name, change.changed) == ("heappush", (1,))


def test_a_drop_past_a_site_s_first_runs_keeps_the_run_as_the_call_was_given_it() -> None:
    # Given a version of `heappush` that only appends, which agrees with the real call on a list
    # whose items are smaller than the pushed one
    def appending(heap: list[object], item: object) -> object:
        heap.append(item)
        return None

    with using("_heapq.heappush", appending) as sink:
        lists = [[1], [2], [3], [9]]
        n = ConcolicInt.made(5, expression="n", sink=sink)

        # When one call site pushes 5 four times, the fourth onto a list the version gets wrong
        for each in lists:
            items = ConcolicList.made(
                [ConcolicInt.made(each[0], ["[]", "items", 0], sink)], "i", sink
            )
            answer(called(heapq.heappush)(given(items), given(n)), "heapq.heappush")

    # Then the version is dropped on the fourth call, and the run kept for the drop holds the list
    # the call was given, not the list the version changed
    [drop] = [item for item in sink if type(item) is VersionDrop]
    runs = [item for item in sink if isinstance(item, LossRun)]
    assert drop.run == len(runs) - 1
    assert [(each.name, each.value) for each in runs[drop.run].going_in] == [
        ("arg1", "[9]"),
        ("arg2", "5"),
    ]
