"""A lookup pyct does not follow, a tracked key into a plain dict's own `get` or bracket read
past `LOOKED_UP_MOST` keys or with a key pyct does not compare, or a tracked index into a plain
list or tuple past `LOOKED_UP_MOST` items or a plain str that holds a character past the last one
cvc5 holds: Python answers, a downgrade named `get` or `__getitem__` follows, and a live input
records a run of the loss, whose callee is the method of the container's base type, such as
`dict.get`."""

import contextlib
import json
from collections.abc import Callable, Iterator

import pytest

from pyct.core.entry import bound, losses, watch
from pyct.core.entry.lookups import item
from pyct.core.entry.recorded import MOST_RUNS
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation.branch import Callee, Downgrade, GoingIn, LossRun, SinkItem, VersionDrop
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr
from tests.unit.core.entry.test_calls_in_use_watch import using
from tests.unit.core.entry.test_lookups import Odd, number

# past `LOOKED_UP_MOST`, as `targets.dicts.plain_lookups.LARGE`
LARGE = {f"k{n}": n for n in range(301)}
# small, with a key pyct does not compare: a tuple
MIXED = {("a", 1): 1, "k0": 0}
DICT_GET = Callee("builtins", "dict.get")


@pytest.fixture(autouse=True)
def no_call_open() -> None:
    watch.forget()


@contextlib.contextmanager
def live() -> Iterator[list[SinkItem]]:
    """A live input that records loss runs into the list yielded."""
    sink: list[SinkItem] = []
    losses.start(sink)
    try:
        yield sink
    finally:
        losses.forget()


def text(value: str, sink: list[SinkItem]) -> ConcolicStr:
    return ConcolicStr.made(value, expression="s", sink=sink)


def downgrades(sink: list[SinkItem]) -> list[str]:
    return [each.name for each in sink if type(each) is Downgrade]


def runs(sink: list[SinkItem]) -> list[LossRun]:
    return [each for each in sink if type(each) is LossRun]


@pytest.mark.parametrize(
    ("holder", "key"),
    [(LARGE, "k0"), (LARGE, "zz"), (MIXED, "k0"), (MIXED, "zz")],
    ids=["past-300-hit", "past-300-miss", "uncompared-key-hit", "uncompared-key-miss"],
)
def test_a_tracked_key_into_an_unsearched_get_records_a_loss_run(
    holder: dict[object, int], key: str
) -> None:
    # Given a live input and a tracked str key into a plain dict pyct does not search
    with live() as sink:
        s = text(key, sink)
        # When the target calls holder.get(s, 0), as interception writes the call
        got = answer(called(holder.get)(given(s), given(0)), "holder.get")

    # Then the answer is Python's, a downgrade named get is recorded, and one run of dict.get
    # with no values, as the dict cannot be written
    assert got == holder.get(key, 0)
    assert downgrades(sink) == ["get"]
    assert [(run.callee, run.going_in) for run in runs(sink)] == [(DICT_GET, ())]


def test_an_unsearched_get_that_answers_none_records_no_run() -> None:
    # Given a live input and a tracked key the large dict does not hold
    with live() as sink:
        s = text("zz", sink)
        # When the target calls LARGE.get(s), with no default
        got = answer(called(LARGE.get)(given(s)), "LARGE.get")

    # Then the answer is None, the get downgrade is recorded, and no run
    assert got is None
    assert downgrades(sink) == ["get"]
    assert runs(sink) == []


class Level(int):
    """A class of the target's own, whose objects JSON writes as ints."""


@pytest.mark.parametrize("kind", ["tracked", "object"])
def test_an_unsearched_get_that_answers_data_that_is_not_plain_records_no_run(kind: str) -> None:
    # Given a live input and a large dict whose value at "k0" is a tracked int, or an object
    with live() as sink:
        held = ConcolicInt.made(0, expression="n", sink=sink) if kind == "tracked" else Level(0)
        holder = {**LARGE, "k0": held}
        s = text("k0", sink)
        # When the target calls holder.get(s, 0)
        got = answer(called(holder.get)(given(s), given(0)), "holder.get")

    # Then the target gets that value, the get downgrade is recorded, and no run
    assert got is held
    assert downgrades(sink) == ["get"]
    assert runs(sink) == []


def test_an_unsearched_get_on_a_dict_that_can_be_written_records_its_values() -> None:
    # Given a live input and a small dict with a key pyct does not compare, a str subclass
    holder = {Odd("b"): 5, "a": 1}
    with live() as sink:
        s = text("a", sink)
        # When the target calls holder.get(s)
        got = answer(called(holder.get)(given(s)), "holder.get")

    # Then the run of dict.get holds the dict's JSON text, then the tracked key
    assert got == 1
    [run] = runs(sink)
    assert run.callee == DICT_GET
    assert run.going_in == (
        GoingIn("arg1", '{"b": 5, "a": 1}', False),
        GoingIn("arg2", '"a"', True),
    )


def test_an_unsearched_get_with_a_default_that_cannot_be_written_records_no_values() -> None:
    # Given a live input and a small dict with a key pyct does not compare, which can be written
    holder = {Odd("b"): 5, "a": 1}
    with live() as sink:
        s = text("a", sink)
        # When the target calls holder.get(s, object()), whose default cannot be written
        got = answer(called(holder.get)(given(s), given(object())), "holder.get")

    # Then the answer is Python's, and one run of dict.get with no values
    assert got == 1
    assert [(run.callee, run.going_in) for run in runs(sink)] == [(DICT_GET, ())]


def test_an_unsearched_get_records_its_first_runs_at_a_site_only() -> None:
    # Given a live input and a tracked key into the large dict
    with live() as sink:
        s = text("k0", sink)
        # When one site calls LARGE.get(s, 0) once more than a site's runs kept
        for _ in range(MOST_RUNS + 1):
            answer(called(LARGE.get)(given(s), given(0)), "LARGE.get")

    # Then only the site's first runs are recorded
    assert len(runs(sink)) == MOST_RUNS


def length_less_two(container: dict[str, int], key: str, default: object = None) -> object:
    return bound.len(key) - 2  # pyrefly: ignore[unsupported-operation]


def length(container: dict[str, int], key: str, default: object = None) -> object:
    return bound.len(key)


def test_an_unsearched_get_hands_on_the_answer_of_a_version_in_use() -> None:
    # Given a version of dict.get in use that gives len(key) - 2, Python's answer for "k0"
    with using(DICT_GET.name, length_less_two) as sink:
        s = text("k0", sink)
        # When the target calls LARGE.get(s, 0)
        got = answer(called(LARGE.get)(given(s), given(0)), "LARGE.get")

    # Then the target gets Python's answer tracked by the version's term, and no downgrade
    assert type(got) is ConcolicInt
    assert int.__int__(got) == 0
    assert downgrades(sink) == []


def test_an_unsearched_get_puts_the_drop_of_a_version_in_use_in_the_sink() -> None:
    # Given a version of dict.get in use whose answer for "k0" is not Python's
    with using(DICT_GET.name, length) as sink:
        s = text("k0", sink)
        # When the target calls LARGE.get(s, 0)
        got = answer(called(LARGE.get)(given(s), given(0)), "LARGE.get")

    # Then the target gets Python's answer, the get downgrade, and the version's drop
    assert (type(got), got) == (int, 0)
    assert downgrades(sink) == ["get"]
    assert [each.name for each in sink if type(each) is VersionDrop] == [DICT_GET.name]


DICT_GETITEM = Callee("builtins", "dict.__getitem__")
# past `LOOKED_UP_MOST`, as `targets.lists.plain_lookups.NUMS`
NUMS = list(range(301))


@pytest.mark.parametrize("holder", [LARGE, MIXED], ids=["past-300", "uncompared-key"])
def test_a_tracked_key_into_an_unsearched_bracket_read_records_a_loss_run(
    holder: dict[object, int],
) -> None:
    # Given a live input and a tracked str key into a plain dict pyct does not search
    with live() as sink:
        s = text("k0", sink)
        # When the target reads holder[s]
        got = item(holder, s)

    # Then the answer is Python's, a downgrade named __getitem__ is recorded, and one run of
    # dict.__getitem__ with no values, as the dict cannot be written
    assert got == 0
    assert downgrades(sink) == ["__getitem__"]
    assert [(run.callee, run.going_in) for run in runs(sink)] == [(DICT_GETITEM, ())]


def test_a_tracked_index_into_a_list_past_the_limit_records_its_values() -> None:
    # Given a live input and a tracked int index into a plain list of 301 small ints
    with live() as sink:
        n = number(7, sink)
        # When the target reads NUMS[n]
        got = item(NUMS, n)

    # Then the run of list.__getitem__ holds the list's JSON text, then the tracked index
    assert got == 7
    [run] = runs(sink)
    assert run.callee == Callee("builtins", "list.__getitem__")
    assert run.going_in == (GoingIn("arg1", json.dumps(NUMS), False), GoingIn("arg2", "7", True))


def test_a_tracked_index_into_a_tuple_past_the_limit_records_no_values() -> None:
    # Given a live input and a tracked int index into a plain tuple of 301 items
    with live() as sink:
        n = number(7, sink)
        # When the target reads the tuple at n
        got = item(tuple(NUMS), n)

    # Then the answer is Python's, the __getitem__ downgrade, and one run of tuple.__getitem__
    # with no values, as a tuple cannot be written
    assert got == 7
    assert downgrades(sink) == ["__getitem__"]
    assert [(run.callee, run.going_in) for run in runs(sink)] == [
        (Callee("builtins", "tuple.__getitem__"), ())
    ]


@pytest.mark.parametrize(
    ("holder", "make", "key", "error"),
    [(LARGE, text, "zz", KeyError), (NUMS, number, 400, IndexError)],
    ids=["dict-miss", "list-past-end"],
)
def test_a_bracket_read_that_raises_records_no_run(
    holder: object, make: Callable[..., object], key: object, error: type[Exception]
) -> None:
    # Given a live input and a tracked key the large dict does not hold, or a tracked index past
    # the long list's end
    with live() as sink, pytest.raises(error):
        # When the target reads holder[key]
        item(holder, make(key, sink))

    # Then Python's read raises, and neither a run nor a downgrade is recorded
    assert runs(sink) == []
    assert downgrades(sink) == []


def test_a_tracked_index_into_a_str_past_the_last_character_records_a_loss_run() -> None:
    # Given a live input and a tracked int index into a plain str that holds a character past
    # the last one cvc5 holds
    with live() as sink:
        n = number(0, sink)
        # When the target reads the str at n
        got = item("ab\U00030000", n)

    # Then the answer is Python's, the __getitem__ downgrade, and one run of str.__getitem__
    # whose values are the text, then the tracked index
    assert got == "a"
    assert downgrades(sink) == ["__getitem__"]
    [run] = runs(sink)
    assert run.callee == Callee("builtins", "str.__getitem__")
    assert run.going_in == (
        GoingIn("arg1", json.dumps("ab\U00030000"), False),
        GoingIn("arg2", "0", True),
    )
