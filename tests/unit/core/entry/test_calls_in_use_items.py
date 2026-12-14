"""A version in use whose call answers a tuple or list: on a match of their JSON texts the target
gets a new container of the real answer's type, each item tracked where the version's item is, and
the real answer, with its downgrade, when no item is. Here at int's `__pow__`, made by hand to
answer a tuple or list, through foundation's slot, with versions set by hand."""

from collections import namedtuple
from collections.abc import Sequence
from typing import cast

import pytest

from pyct.core.foundation.branch import Branch, DropReason
from pyct.core.foundation.values import downgraded
from pyct.core.numbers.ints import ConcolicInt
from tests.unit.core.entry.test_calls_in_use import downgrades, drops, tracked, using

Pair = namedtuple("Pair", ["low", "high"])


def lost_pow(n: ConcolicInt, answer: Sequence[object]) -> Sequence[object]:
    """What the target gets from a call of int's `__pow__` on ``n`` whose real answer is
    ``answer``, a loss at the caller's line."""
    lost = downgraded(int, "__pow__", calling=lambda *values: answer)
    return cast("Sequence[object]", lost(n, 1, 4))


def by_four(n: int, other: int, mod: int) -> object:
    return (n % 4, n // 4)


def test_a_tuple_answer_is_a_tuple_of_the_real_items_each_tracked() -> None:
    # Given int's `__pow__` in use with a version that answers a tuple of two terms
    with using(by_four) as sink:
        # When its call on a tracked 13 answers the tuple (1, 3)
        got = lost_pow(tracked(13, sink), (1, 3))
        _ = bool(got[1] == 7)

    # Then the target gets a tuple of the real items, each tracked with the version's term, no
    # downgrade or drop is recorded, and a later fork on an item is marked
    assert type(got) is tuple
    items = cast("Sequence[ConcolicInt]", got)
    assert [(type(each), int.__int__(each), each.expression) for each in items] == [
        (ConcolicInt, 1, ["%", "n", 4]),
        (ConcolicInt, 3, ["//", "n", 4]),
    ]
    assert (downgrades(sink), drops(sink)) == ([], [])
    [fork] = [item for item in sink if type(item) is Branch]
    assert (fork.expression, fork.summary) == (["==", ["//", "n", 4], 7], True)


@pytest.mark.parametrize("container", [tuple, list])
def test_a_list_answer_is_a_list_whichever_container_the_version_gave(container: type) -> None:
    # Given int's `__pow__` in use with a version that answers a tuple, or a list, of two terms
    def version(n: int, other: int, mod: int) -> object:
        return container(by_four(n, other, mod))

    with using(version) as sink:
        # When its call on a tracked 13 answers the list [1, 3]
        got = lost_pow(tracked(13, sink), [1, 3])

    # Then the target gets a list, each item tracked
    assert type(got) is list
    assert [type(each) for each in got] == [ConcolicInt, ConcolicInt]
    assert drops(sink) == []


def test_an_item_the_version_gave_with_no_term_stays_plain() -> None:
    # Given int's `__pow__` in use with a version whose second item is a constant
    def half_constant(n: int, other: int, mod: int) -> object:
        return (n % 4, 3)

    with using(half_constant) as sink:
        # When its call on a tracked 13 answers the tuple (1, 3)
        got = lost_pow(tracked(13, sink), (1, 3))

    # Then the first item is tracked, the second is the plain real item, and no downgrade is
    # recorded
    assert type(got) is tuple
    assert [type(each) for each in got] == [ConcolicInt, int]
    assert downgrades(sink) == []


@pytest.mark.parametrize("real", [(), [], (1, 3)])
def test_an_answer_with_no_tracked_item_is_the_real_answer_with_its_downgrade(
    real: Sequence[object],
) -> None:
    # Given int's `__pow__` in use with a version that answers the real answer's items as constants
    def constants(n: int, other: int, mod: int) -> object:
        return real

    with using(constants) as sink:
        # When its call on a tracked 13 answers that tuple or list
        got = lost_pow(tracked(13, sink), real)

    # Then the target gets the real answer itself, the downgrade is recorded, and the version is
    # not dropped
    assert got is real
    assert [each.name for each in downgrades(sink)] == ["__pow__"]
    assert drops(sink) == []


def test_only_a_tuple_or_list_of_exact_scalars_is_tracked() -> None:
    # Given int's `__pow__` in use with a version that answers a tuple of two terms
    with using(by_four) as sink:
        held = ConcolicInt.made(1, expression="k", sink=sink)
        cases: list[Sequence[object]] = [Pair(1, 3), (held, 3), [[1], 3], (None, 3)]
        # When its call on a tracked 13 answers a tuple subclass, a tuple that holds a tracked
        # item, a list that holds a list, a tuple that holds None, and a plain tuple
        handed = [lost_pow(tracked(13, sink), real) for real in cases]
        plain = lost_pow(tracked(13, sink), (1, 3))

    # Then each but the plain tuple is handed on as it is, and the plain tuple is tracked
    assert all(got is real for got, real in zip(handed, cases, strict=True))
    assert [type(each) for each in plain] == [ConcolicInt, ConcolicInt]
    assert drops(sink) == []


def test_a_tuple_answer_with_one_item_wrong_drops_the_version() -> None:
    # Given int's `__pow__` in use with a version whose second item is wrong
    def wrong(n: int, other: int, mod: int) -> object:
        return (n % 4, 0)

    with using(wrong) as sink:
        # When its call on a tracked 13 answers the tuple (1, 3)
        got = lost_pow(tracked(13, sink), (1, 3))

    # Then the target gets the real answer with its downgrade, and the drop writes both answers as
    # Python writes them
    assert got == (1, 3)
    assert [each.name for each in downgrades(sink)] == ["__pow__"]
    assert [(each.value, each.got, each.reason) for each in drops(sink)] == [
        ("(1, 3)", "(1, 0)", DropReason.MISMATCH)
    ]
