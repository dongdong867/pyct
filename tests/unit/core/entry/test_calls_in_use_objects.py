"""A version of a call that answered None or an object, in use under the call's name: it runs on
the tracked values of each such call, and only says which of the two the call gives."""

import contextlib
from collections.abc import Callable, Iterator

import pytest

from pyct.core.entry import in_use, losses, watch
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse
from pyct.core.entry.recorded import MOST_RUNS
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import (
    Branch,
    Downgrade,
    DropReason,
    LossRun,
    SinkItem,
    VersionDrop,
)
from pyct.core.strs.strs import ConcolicStr


class Found:
    """What a matching call gives."""


def look(s: str, mark: str = "", last: str = "") -> object:
    """A function outside the target's package: an object for a text that starts with ``a``,
    else None, read so that nothing is recorded."""
    return Found() if str.startswith(str.__str__(s), "a") else None


def plain_look(s: str) -> object:
    """A function outside the target's package that gives plain data for ``p``."""
    return 1 if str.__str__(s) == "p" else None


LOOK = f"{__name__}.look(_)"


@pytest.fixture(autouse=True)
def no_call_open() -> None:
    watch.forget()


@contextlib.contextmanager
def using(name: str, version: Callable[..., object]) -> Iterator[list[SinkItem]]:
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


def says(s: str) -> object:
    return True if s.startswith("a") else None


def tracked(text: str, sink: list[SinkItem]) -> str:
    return ConcolicStr.made(text, "s", sink)


def looked(s: str) -> object:
    return answer(called(look)(given(s)), "look")


def of[Item](sink: list[SinkItem], kind: type[Item]) -> list[Item]:
    return [item for item in sink if isinstance(item, kind)]


def test_a_version_that_stands_for_none_keeps_the_note() -> None:
    with using(LOOK, says) as sink:
        got = looked(tracked("x", sink))

    assert got is None
    [note] = of(sink, Downgrade)
    assert note.not_plain
    assert len(of(sink, Branch)) == 1
    assert of(sink, VersionDrop) == []


def test_an_object_answer_is_the_call_s_own_and_keeps_its_note() -> None:
    with using(LOOK, says) as sink:
        real = looked(tracked("ab", sink))

    assert type(real) is Found
    [note] = of(sink, Downgrade)
    assert note.not_plain
    assert len(of(sink, Branch)) == 1
    assert of(sink, VersionDrop) == []


@pytest.mark.parametrize(
    ("text", "was", "gave"), [("x", "None", "True"), ("ab", "an object", "None")]
)
def test_a_version_that_says_the_other_one_is_dropped(text: str, was: str, gave: str) -> None:
    def wrong(s: str) -> object:
        return True if s == "x" else None

    with using(LOOK, wrong) as sink:
        looked(tracked(text, sink))

    [run] = of(sink, LossRun)
    [drop] = of(sink, VersionDrop)
    assert (run.call, [each.value for each in run.going_in]) == (LOOK, [f'"{text}"'])
    assert (drop.name, drop.value, drop.got, drop.reason, drop.run) == (
        LOOK,
        was,
        gave,
        DropReason.MISMATCH,
        0,
    )
    assert len(of(sink, Downgrade)) == 1


def test_a_version_that_raises_is_dropped_and_not_tried_again() -> None:
    ran = []

    def breaks(s: str) -> object:
        ran.append(s)
        raise ValueError

    with using(LOOK, breaks) as sink:
        looked(tracked("x", sink))
        looked(tracked("y", sink))

    [drop] = of(sink, VersionDrop)
    assert (drop.got, drop.reason, len(ran)) == ("ValueError", DropReason.RAISED, 1)
    assert len(of(sink, Downgrade)) == 2


def test_each_call_of_a_loop_uses_the_version_and_a_late_drop_records_its_call() -> None:
    texts = ["x", "y", "z", "w", "ab"]

    def none_always(s: str) -> object:
        return True if s == "never" else None

    with using(LOOK, none_always) as sink:
        for text in texts:
            looked(tracked(text, sink))

    [drop] = of(sink, VersionDrop)
    runs = of(sink, LossRun)
    assert len(of(sink, Downgrade)) == len(texts)
    assert len(runs) == MOST_RUNS + 1
    assert drop.run is not None
    assert [each.value for each in runs[drop.run].going_in] == ['"ab"']
    assert runs[drop.run].call == LOOK


def test_the_version_takes_the_tracked_values_in_the_order_of_the_name() -> None:
    seen: list[tuple[str, str]] = []
    name = f"{__name__}.look(_, last=_, mark='m')"

    def both(first: str, second: str) -> object:
        seen.append((str(first), str(second)))
        return None

    with using(name, both) as sink:
        s = ConcolicStr.made("x", "s", sink)
        t = ConcolicStr.made("t", "t", sink)
        answer(called(look, ((2, "m"),), ("mark", "last"))(given(s), last=given(t)), "look")

    assert seen == [("x", "t")]


def test_another_call_of_the_function_is_as_it_was() -> None:
    ran = []

    def counted(s: str) -> object:
        ran.append(s)
        return None

    with using(f"{__name__}.look(_, 'other')", counted) as sink:
        for text in ["x", "y", "z", "w"]:
            looked(tracked(text, sink))

    assert ran == []
    assert len(of(sink, Downgrade)) == 4
    assert [run.call for run in of(sink, LossRun)] == [LOOK, LOOK, LOOK]


def test_plain_data_is_left_to_the_path_it_took() -> None:
    ran = []
    name = f"{__name__}.plain_look(_)"

    def counted(s: str) -> object:
        ran.append(s)
        return None

    with using(name, counted) as sink:
        for text in ["x", "y", "z", "p"]:
            answer(called(plain_look)(given(tracked(text, sink))), "plain_look")

    assert len(ran) == 3
    # the fourth call, past the first runs, records none, as with no version in use
    assert [run.unfit for run in of(sink, LossRun)] == ["None", "None", "None"]
    assert of(sink, VersionDrop) == []
