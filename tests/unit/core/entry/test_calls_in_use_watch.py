"""A version in use at a watched call and at a `math` call pyct does not follow: the version
runs on the arguments as the watch was given them, each list as a copy made then, or on the
`math` call's arguments, and on a match the target gets the real answer tracked."""

import builtins
import contextlib
import json
import math
import textwrap
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pyct.core.entry import going_in, in_use, losses, substitutes, watch
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse
from pyct.core.entry.recorded import MOST_RUNS
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import Downgrade, LossRun, SinkItem, VersionDrop
from pyct.core.lists.lists import ConcolicList
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr

type Version = Callable[..., object]

DEDENT = "textwrap.dedent"


@pytest.fixture(autouse=True)
def no_call_open() -> None:
    watch.forget()


@contextlib.contextmanager
def using(name: str, version: Version, *, alone: bool = True) -> Iterator[list[SinkItem]]:
    """A live input whose call runs alone unless ``alone`` is False, ``version`` in use for the
    function ``name``, whose sink is the list yielded."""
    VERSIONS_IN_USE[name] = VersionInUse(version)
    sink: list[SinkItem] = []
    in_use.start()
    losses.start(sink, alone=alone)
    try:
        yield sink
    finally:
        losses.forget()
        in_use.forget()
        escapes.forget()
        VERSIONS_IN_USE.clear()


def stripped(s: str) -> object:
    return s.strip()


def downgrades(sink: list[SinkItem]) -> list[Downgrade]:
    return [item for item in sink if type(item) is Downgrade]


def test_a_watched_call_s_version_runs_on_its_arguments_as_given() -> None:
    with using(DEDENT, stripped) as sink:
        s = ConcolicStr.made("  ab", "s", sink)
        t = answer(called(textwrap.dedent)(given(s)), "textwrap.dedent")

    assert type(t) is ConcolicStr
    assert (str(t), t.expression) == ("ab", ["strip", "s"])
    assert downgrades(sink) == []


def grown(items: list[object]) -> int:
    """A Python function outside the target's package, which adds to its list."""
    items.append(0)
    return len(items)


def test_a_watched_call_s_version_reads_each_list_as_it_was_given() -> None:
    seen: list[int] = []

    def counted(items: list[object]) -> object:
        seen.append(len(items))
        return len(items) + 1

    with using(f"{grown.__module__}.grown", counted) as sink:
        items: list[object] = [ConcolicInt.made(3, expression="x", sink=sink)]
        n = answer(called(grown)(given(items)), "grown")

    assert (n, items[1:], seen) == (2, [0], [1])
    assert [item for item in sink if type(item) is VersionDrop] == []


def gave_n(n: int, m: int) -> object:
    return n


def test_a_math_call_s_version_runs_on_its_arguments() -> None:
    gcd = substitutes.call(math.gcd)
    with using("math.gcd", gave_n) as sink:
        n = ConcolicInt.made(12, expression="n", sink=sink)
        k = gcd(n, 0)

    assert type(k) is ConcolicInt
    assert (int.__int__(k), k.expression) == (12, "n")
    assert downgrades(sink) == []


def test_a_watched_call_in_a_call_that_does_not_run_alone_keeps_its_downgrade() -> None:
    with using(DEDENT, stripped, alone=False) as sink:
        s = ConcolicStr.made("  ab", "s", sink)
        t = answer(called(textwrap.dedent)(given(s)), "d")

    assert type(t) is str
    assert [each.name for each in downgrades(sink)] == ["d"]


def lstripped(s: str) -> object:
    return s.lstrip()


def test_a_watched_call_dropped_past_its_first_runs_keeps_the_run_it_failed_on() -> None:
    texts = [" a", " b", " c", " d\n e"]
    with using(DEDENT, lstripped) as sink:
        for text in texts:
            s = ConcolicStr.made(text, "s", sink)
            answer(called(textwrap.dedent)(given(s)), "textwrap.dedent")

    runs = [item for item in sink if type(item) is LossRun]
    assert len(runs) == MOST_RUNS + 1 == len(texts)
    assert runs[-1].going_in[0].value == json.dumps(" d\n e")
    [drop] = [item for item in sink if type(item) is VersionDrop]
    assert drop.run == MOST_RUNS
    assert sink.index(drop) > sink.index(runs[-1])


def test_only_a_watched_call_of_a_function_in_use_keeps_its_arguments_as_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[object] = []

    def copying(value: object) -> object:
        copied.append(value)
        return value

    monkeypatch.setattr(going_in, "as_it_went_in", copying)
    with using(DEDENT, stripped) as sink:
        for text in [" a", " b", " c"]:
            s = ConcolicStr.made(text, "s", sink)
            answer(called(textwrap.dedent)(given(s)), "textwrap.dedent")
            answer(called(textwrap.indent)(given(s), " "), "textwrap.indent")

    assert [str(each) for each in copied] == [" a", " b", " c"]


def test_a_watched_call_of_a_function_in_use_runs_no_import_once_it_recorded_its_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    imported: list[str] = []
    real = builtins.__import__

    def counted(name: str, *args: Any, **kwargs: Any) -> object:
        imported.append(name)
        return real(name, *args, **kwargs)

    t: object = None
    with using(DEDENT, stripped) as sink:
        for each in range(MOST_RUNS + 2):
            if each == MOST_RUNS:
                monkeypatch.setattr(builtins, "__import__", counted)
            t = answer(called(textwrap.dedent)(given(ConcolicStr.made(" ab", "s", sink))), "d")
        monkeypatch.undo()

    assert type(t) is ConcolicStr
    assert imported == []


class Ended(BaseException):
    """What the input's deadline raises, which no handler of a version's own stops."""


def ended(s: str) -> object:
    raise Ended


def test_a_deadline_inside_a_version_far_short_of_its_time_limit_is_no_drop() -> None:
    with using(DEDENT, ended) as sink:
        s = ConcolicStr.made("  ab", "s", sink)
        with pytest.raises(Ended):
            answer(called(textwrap.dedent)(given(s)), "textwrap.dedent")

        assert [item for item in sink if type(item) is VersionDrop] == []


def test_an_operation_with_no_method_on_its_base_type_still_reaches_the_target_s_result() -> None:
    with using(DEDENT, stripped) as sink:
        s = ConcolicStr.made("ab", "s", sink)
        joined = "\U00030000" + s

    assert joined == "\U00030000ab"
    [run] = [item for item in sink if type(item) is LossRun]
    assert (run.name, run.callee) == ("__radd__", None)


def test_a_bound_method_s_version_is_called_with_its_receiver_first() -> None:
    seen: list[tuple[object, str]] = []

    def found(receiver: str, sub: str) -> object:
        seen.append((receiver, str(sub)))
        return receiver.find(sub)

    with using("builtins.str.find", found) as sink:
        c = ConcolicStr.made("b", "c", sink)
        at = answer(called("abc".find)(given(c)), "find")

    assert (at, seen) == (1, [("abc", "b")])
    assert [item for item in sink if type(item) is VersionDrop] == []


def appended(first: int, items: list[object]) -> None:
    """A Python function outside the target's package, which adds to its list through the base
    type, so pyct does not follow the change."""
    list.append(items, first)


def appending(first: int, items: list[Any]) -> None:
    # the item written back is read through the tracked list, so it carries a term
    items[0] = items[0]
    items.append(first)


def test_a_version_gets_a_constant_before_the_list_the_call_changes() -> None:
    name = f"{appended.__module__}.appended"
    with using(name, appending) as sink:
        items = ConcolicList.made([3], "items", sink)
        answer(called(appended, ((1, 7),))(7, given(items)), "appended")

    # the version matched: no drop, no downgrade, and the list stays tracked
    assert [item for item in sink if type(item) is VersionDrop] == []
    assert downgrades(sink) == []
    assert type(list.__getitem__(items, 0)) is ConcolicInt
    assert list.copy(items) == [3, 7]


def tail(s: str, start: int = 0) -> str:
    """A Python function outside the target's package, with a parameter a call can name."""
    return str.__getitem__(s, slice(int.__index__(start), None))


def test_a_version_gets_each_keyword_argument_by_its_name() -> None:
    def later(s: str, stop: int = 0, start: int = 0) -> object:
        assert stop == 0
        return s[start:]

    with using(f"{tail.__module__}.tail", later) as sink:
        s = ConcolicStr.made("abc", "s", sink)
        n = ConcolicInt.made(1, expression="n", sink=sink)
        t = answer(called(tail, (), ("start",))(given(s), start=given(n)), "tail")

    assert type(t) is ConcolicStr
    assert str(t) == "bc"
    assert [item for item in sink if type(item) is VersionDrop] == []


def found(s: str) -> str | None:
    """A Python function outside the target's package, which answers None for a blank str."""
    return str.strip(s) or None


def test_a_version_stays_in_use_past_an_answer_of_none() -> None:
    with using(f"{found.__module__}.found", stripped) as sink:
        blank = ConcolicStr.made("  ", "s", sink)
        nothing = answer(called(found)(given(blank)), "found")
        padded = ConcolicStr.made(" a", "s", sink)
        t = answer(called(found)(given(padded)), "found")

    # the None is the real answer and a loss; the next call is still the version's
    assert nothing is None
    assert [each.name for each in downgrades(sink)] == ["found"]
    assert [item for item in sink if type(item) is VersionDrop] == []
    assert type(t) is ConcolicStr
    assert (str(t), t.expression) == ("a", ["strip", "s"])


def around(s: str, items: list[int]) -> str:
    """A function outside the target's package that calls one answering None on the value, adds
    to its list past pyct, and loses the value itself."""
    answer(called(found)(given(s[:0])), "found")
    list.append(items, 0)
    return str.strip(s)


def test_a_call_around_one_that_answered_none_keeps_its_version_run_and_change() -> None:
    def version(s: str, items: list[int]) -> str:
        appending(0, items)
        return s.strip()

    name = f"{around.__module__}.around"
    with using(name, version) as sink:
        padded = ConcolicStr.made(" a", "s", sink)
        items = ConcolicList.made([3], "items", sink)
        t = answer(called(around)(given(padded), given(items)), "around")

    # the outer call is judged as with no inner loss: its version answers, its run is recorded
    assert [each.not_plain for each in downgrades(sink)] == [True]
    assert type(t) is ConcolicStr
    assert [each.name for each in sink if type(each) is LossRun and each.unfit is None] == [
        "around"
    ]
    assert [item for item in sink if type(item) is VersionDrop] == []
    assert list(items) == [3, 0]


def test_a_call_in_a_version_s_own_code_leaves_no_run_to_skip() -> None:
    def version(s: str) -> str:
        answer(called([].append)(given(s)), "[].append")
        return s.strip()

    with using(f"{found.__module__}.found", version) as sink:
        padded = ConcolicStr.made(" a", "s", sink)
        answer(called(found)(given(padded)), "found")
        unfit = [item for item in sink if type(item) is LossRun and item.unfit is not None]

        # the same call from the target still records that its answer is not plain data
        answer(called([].append)(given(padded)), "[].append")

    assert unfit == []
    assert [item.name for item in sink if type(item) is LossRun and item.unfit] == ["[].append"]
