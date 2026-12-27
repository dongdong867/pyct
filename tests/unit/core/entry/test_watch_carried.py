"""Which answers that are not plain data a watched call counts as a loss: None, and an object
that gives the tracked value back in no way pyct can read."""

import ast
import asyncio
import builtins
import collections
import copy
import dataclasses
import datetime
import decimal
import errno
import functools
import io
import pathlib
import re
import types
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple, NoReturn

import pytest

from pyct.core.entry import losses, watch
from pyct.core.entry.carried import MOST_PARTS, may_carry
from pyct.core.entry.in_use import answer_kind
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation.branch import Downgrade, SinkItem
from pyct.core.lists.lists import ConcolicList
from pyct.core.strs.strs import ConcolicStr
from pyct.execution.tally import Tally
from pyct.intercept.substitute import substitute


@pytest.fixture(autouse=True)
def no_call_open() -> None:
    watch.forget()


def made(sink: list[SinkItem], value: str = "ab") -> ConcolicStr:
    return ConcolicStr.made(value, expression="s", sink=sink)


def names(sink: list[SinkItem]) -> list[str]:
    return [item.name for item in sink if isinstance(item, Downgrade)]


def counted(function: Callable[..., object], *, unused: bool = False) -> bool:
    """Whether a call of ``function`` on a tracked str records a loss, its answer handed back."""
    sink: list[SinkItem] = []
    held: list[object] = []

    def kept(s: str) -> object:
        held.append(function(s))
        return held[0]

    got = answer(called(kept)(given(made(sink))), "f", unused)

    assert got is held[0]
    return names(sink) == ["f"]


class Box:
    def __init__(self, value: object) -> None:
        self.value = value


class Slotted:
    __slots__ = ("unset", "value")

    def __init__(self, value: object) -> None:
        self.value = value


class Pair(NamedTuple):
    first: object
    second: int


@dataclasses.dataclass(frozen=True)
class Record:
    value: object


class Rows(list[object]):
    pass


class Awaited:
    def __init__(self) -> None:
        self.value = 1

    def __await__(self) -> Iterator[None]:
        yield


def closure(s: str) -> Callable[[], str]:
    return lambda: s


def generating(s: str) -> Iterator[str]:
    yield s


async def later(s: str) -> str:
    return s


async def streaming(s: str) -> Any:
    yield s


def coroutine(s: str) -> object:
    made_one = later(s)
    made_one.close()
    return made_one


@pytest.mark.parametrize(
    "function",
    [
        pytest.param(enumerate, id="enumerate"),
        pytest.param(lambda s: zip(s, s, strict=True), id="zip"),
        pytest.param(iter, id="iter"),
        pytest.param(lambda s: copy.copy([s]), id="a copy of a list"),
        pytest.param(lambda s: copy.copy(Box(s)), id="a copy of an instance"),
        pytest.param(lambda s: {s}, id="a set"),
        pytest.param(lambda s: collections.deque([s]), id="a deque"),
        pytest.param(lambda s: Rows([s]), id="a list subclass"),
        pytest.param(lambda s: {"k": [s]}, id="a list in a dict"),
        pytest.param(ValueError, id="an exception's args"),
        pytest.param(lambda s: Pair(s, 1), id="a named tuple"),
        pytest.param(Record, id="a dataclass"),
        pytest.param(Slotted, id="a slotted object"),
        pytest.param(lambda s: Box([s]), id="an attribute's list"),
        pytest.param(lambda s: types.SimpleNamespace(value=s), id="a namespace"),
        pytest.param(pathlib.PurePosixPath, id="a path"),
        pytest.param(generating, id="a generator"),
        pytest.param(coroutine, id="a coroutine"),
        pytest.param(streaming, id="an async generator"),
        pytest.param(lambda _s: Awaited(), id="an awaitable"),
        pytest.param(lambda _s: asyncio.Future, id="a class"),
        pytest.param(lambda s: functools.partial(print, s), id="a partial"),
        pytest.param(closure, id="a closure"),
        pytest.param(lambda s: Box(s).__init__, id="a bound method"),
        # an iterator by its `__next__`, though it gives back plain lines
        pytest.param(io.StringIO, id="a StringIO"),
        pytest.param(lambda _s: types.MappingProxyType({}), id="a mapping proxy"),
        pytest.param(lambda _s: [object()] * (MOST_PARTS + 1), id="a list past the bound"),
        pytest.param(
            lambda _s: types.SimpleNamespace(**dict.fromkeys(map(str, range(MOST_PARTS + 1)))),
            id="attributes past the bound",
        ),
    ],
)
def test_an_answer_that_may_give_the_value_back_is_no_loss(
    function: Callable[..., object],
) -> None:
    assert not counted(function)


@pytest.mark.parametrize(
    "function",
    [
        pytest.param(lambda _s: None, id="None"),
        pytest.param(lambda _s: object(), id="an object"),
        pytest.param(lambda _s: [1, object()], id="a list holding an object"),
        pytest.param(lambda _s: [None], id="a list holding None"),
        pytest.param(lambda s: re.match("a", s), id="re.match"),
        # built from plain values: building one from the tracked str records inside the call
        pytest.param(lambda _s: re.compile("a"), id="a pattern"),
        pytest.param(lambda _s: decimal.Decimal("1"), id="Decimal"),
        pytest.param(lambda _s: datetime.date(2020, 1, 1), id="date"),
        pytest.param(lambda _s: Box("other"), id="an instance holding another str"),
        pytest.param(lambda _s: ValueError("bad"), id="an exception's message"),
        pytest.param(lambda _s: [object()] * MOST_PARTS, id="a list at the bound"),
    ],
)
def test_none_and_an_object_that_lost_the_value_are_a_loss(
    function: Callable[..., object],
) -> None:
    assert counted(function)


class Guarded:
    """Raises from each method that reading it as a value could run."""

    def _refuse(self, *_: object) -> NoReturn:
        raise AssertionError("the target's code ran")

    __getattribute__ = __getattr__ = __iter__ = __len__ = __getitem__ = _refuse
    __eq__ = __bool__ = __repr__ = __str__ = __hash__ = __contains__ = _refuse
    value = property(_refuse)
    __class__ = property(_refuse)  # pyrefly: ignore[bad-override]


def test_no_code_of_an_answer_runs_as_it_is_checked() -> None:
    guarded = Guarded()
    guarded.held = 1

    assert counted(lambda _s: guarded)
    assert counted(lambda _s: [guarded])


def test_an_argument_or_the_receiver_given_back_is_no_loss() -> None:
    sink: list[SinkItem] = []
    other, holder = object(), Box(1)

    def second(_s: str, kept: object) -> object:
        return kept

    def itself(box: Box, _s: str) -> Box:
        return box

    assert answer(called(second)(given(made(sink)), given(other)), "second") is other
    method = types.MethodType(itself, holder)
    assert answer(called(method)(given(made(sink))), "itself") is holder

    assert names(sink) == []


@pytest.mark.parametrize(
    "function",
    [
        pytest.param(lambda _s: None, id="None"),
        pytest.param(lambda _s: object(), id="an object"),
    ],
)
def test_an_unused_answer_that_is_not_plain_is_no_loss(function: Callable[..., object]) -> None:
    assert not counted(function, unused=True)


def test_an_unused_plain_answer_is_still_a_loss() -> None:
    assert counted(lambda _s: 1, unused=True)


def test_none_from_a_tracked_list_s_own_method_is_no_loss() -> None:
    sink: list[SinkItem] = []
    items = ConcolicList.made([], "xs", sink)

    answer(called(items.append)(given(made(sink))), "xs.append")

    assert names(sink) == []


def test_an_ordered_dict_of_tracked_values_records_nothing() -> None:
    sink: list[SinkItem] = []

    got = answer(called(collections.OrderedDict)(given({"k": made(sink)})), "OrderedDict")

    assert list(got) == ["k"]
    assert names(sink) == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("y = getattr(x, 'none', None)", [], id="a written name's None"),
        pytest.param("y = getattr(x, 'count')", [], id="a written name's object"),
        pytest.param("y = getattr(x, '__doc__')", ["getattr"], id="a written name's str"),
        pytest.param("y = getattr(x, name, None)", ["getattr"], id="a variable name's None"),
    ],
)
def test_a_getattr_of_a_written_name_counts_only_a_plain_answer(
    source: str, expected: list[str]
) -> None:
    sink: list[SinkItem] = []
    code = compile(substitute(ast.parse(source)), "m.py", "exec")
    values = {"x": (made(sink),), "name": "none"}
    exec(code, values)

    assert names(sink) == expected


def _whole(value: object) -> object:
    return [1, 2]


def _forked(value: object) -> object:
    # a comparison of a tracked str the call makes records a fork
    return [1] if value == "ab" else []


def _downgraded(value: object) -> object:
    # `len` here is Python's own, which records a downgrade on a tracked str
    return [len(value)]  # pyrefly: ignore[bad-argument-type]


@pytest.mark.parametrize(
    ("function", "tracked", "reads"),
    [
        pytest.param(_whole, True, 1, id="a judged call, once"),
        pytest.param(_whole, False, 0, id="no tracked argument"),
        pytest.param(_forked, True, 0, id="a fork inside"),
        pytest.param(_downgraded, True, 0, id="a downgrade inside"),
    ],
)
def test_an_answer_is_read_through_only_for_a_call_that_can_show_a_loss(
    monkeypatch: pytest.MonkeyPatch,
    function: Callable[[object], object],
    tracked: bool,
    reads: int,
) -> None:
    # reading an answer through costs as much as it is long, so the reads are counted
    read: list[object] = []
    is_plain_data = losses.is_plain_data

    def counting(value: object) -> bool:
        read.append(value)
        return is_plain_data(value)

    monkeypatch.setattr(losses, "is_plain_data", counting)
    # a tally counts each fork it records, as a live input's sink does
    value = ConcolicStr.made("ab", expression="s", sink=Tally()) if tracked else 3

    _ = answer(called(function)(given(value)), "f")

    assert len(read) == reads


class Holds:
    def __init__(self, value: object) -> None:
        self.held = value


def looped(value: object) -> list[object]:
    """A list that holds itself before the value."""
    found: list[object] = [None, Holds(Holds(value))]
    found[0] = found
    return found


@pytest.mark.parametrize(
    "wrapped",
    [
        pytest.param(lambda s: Holds(Holds(s)), id="an object in an object"),
        pytest.param(lambda s: [Holds(s), Holds(s)], id="a list of objects"),
        pytest.param(lambda s: {"a": Holds(s)}, id="a dict of objects"),
        pytest.param(lambda s: Holds([[(Holds(s),)]]), id="nested containers"),
        pytest.param(lambda s: collections.ChainMap({s: 1}), id="a chain map"),
        pytest.param(looped, id="a cycle"),
        pytest.param(lambda s: Holds(slice(s)), id="a slice"),
        pytest.param(lambda s: [[Holds(0)] * MOST_PARTS], id="past the parts read"),
    ],
)
def test_an_answer_that_holds_the_value_or_cannot_be_read_through_records_nothing(
    wrapped: Callable[[str], object],
) -> None:
    assert not counted(wrapped)


def test_an_answer_read_through_to_no_tracked_value_is_counted() -> None:
    assert counted(lambda s: [Holds(Holds(1)), {"a": Holds("x")}])


def test_the_check_reads_no_builtin_the_target_patched(monkeypatch: pytest.MonkeyPatch) -> None:
    called_next: list[object] = []
    python_s_next = next

    def patched(*args: Any) -> object:
        called_next.append(args)
        return python_s_next(*args)

    answered = Holds([1])
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "next", patched)
        called_next.clear()
        carries = may_carry(answered)
        called = len(called_next)

    assert (carries, called) == (False, 0)


def test_the_type_of_an_answer_is_named_past_its_metaclass() -> None:
    read: list[str] = []

    class Meta(type):
        @property
        def __name__(cls) -> str:  # pyrefly: ignore[bad-override]
            read.append("name")
            return "Patched"

    class Named(metaclass=Meta):
        pass

    assert answer_kind(Named()) == "a Named"
    assert read == []


@pytest.mark.parametrize(
    "raised",
    [
        pytest.param(lambda s: FileNotFoundError(errno.ENOENT, "x", s), id="filename"),
        pytest.param(lambda s: OSError(errno.EXDEV, "x", "a", None, s), id="filename2"),
        pytest.param(lambda s: ImportError("x", name=s), id="an import's name"),
        pytest.param(lambda s: ImportError("x", path=s), id="an import's path"),
        pytest.param(lambda s: NameError("x", name=s), id="a name error's name"),
        pytest.param(lambda s: AttributeError("x", obj=s), id="an attribute error's object"),
        pytest.param(lambda s: SystemExit(s), id="an exit's code"),
        pytest.param(lambda s: StopIteration(s), id="a stop's value"),
        pytest.param(lambda s: UnicodeEncodeError("ascii", s, 0, 1, "x"), id="a unicode object"),
        pytest.param(lambda s: SyntaxError("x", ("f", 1, 1, s)), id="a syntax error's text"),
    ],
)
def test_an_exception_that_holds_the_value_records_nothing(
    raised: Callable[[str], BaseException],
) -> None:
    assert not counted(raised)


def test_an_exception_that_holds_other_data_is_counted() -> None:
    assert counted(lambda _s: FileNotFoundError(errno.ENOENT, "x", "other"))
