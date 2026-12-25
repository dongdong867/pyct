"""A plain str repeated by a tracked int or bool: a tracked str on either side of `*`, plain for
an empty str, and str's own answer and a downgrade for a character cvc5 cannot hold."""

from collections.abc import Callable
from typing import Any
from unittest.mock import ANY

import pytest

from pyct.core.foundation.branch import Branch, Downgrade, SinkItem
from pyct.core.foundation.values import raised_by_target
from pyct.core.numbers.bools import ConcolicBool
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr

# a character past the last one cvc5 holds
PAST_CVC5 = "\U00030000"

type Repeat = Callable[[Any, Any], object]


def _on_the_right(text: Any, count: Any) -> object:
    return text * count


def _on_the_left(text: Any, count: Any) -> object:
    return count * text


SIDES = pytest.mark.parametrize("repeat", [_on_the_right, _on_the_left])


def _count(value: int, sink: list[SinkItem]) -> ConcolicInt | ConcolicBool:
    """A tracked int named n, or a tracked bool with the condition n > 0."""
    if isinstance(value, bool):
        return ConcolicBool.made(value, expression=[">", "n", 0], sink=sink)
    return ConcolicInt.made(value, expression="n", sink=sink)


class Renamed(str):
    """A str of the target's own whose text methods answer something else."""

    def __str__(self) -> str:
        return "zz"

    __repr__ = __str__


class Answers(str):
    """A str of the target's own that answers `*` itself, on either side."""

    def __mul__(self, count: object) -> str:  # pyrefly: ignore[bad-override]
        return "its own"

    __rmul__ = __mul__  # pyrefly: ignore[bad-override]


class Declines(str):
    """A str of the target's own that takes no count."""

    def __mul__(self, count: object) -> Any:  # pyrefly: ignore[bad-override]
        return NotImplemented

    __rmul__ = __mul__  # pyrefly: ignore[bad-override]


@pytest.mark.parametrize(
    ("value", "count"),
    [(3, "n"), (1, "n"), (0, "n"), (-2, "n"), (True, [">", "n", 0]), (False, [">", "n", 0])],
)
@pytest.mark.parametrize(
    ("repeat", "form"),
    [
        (_on_the_right, lambda count: ["*", "'ab'", count]),
        (_on_the_left, lambda count: ["*", count, "'ab'"]),
    ],
)
def test_a_plain_str_by_a_tracked_count_is_a_tracked_str_as_written(
    value: int, count: object, repeat: Repeat, form: Callable[[object], object]
) -> None:
    sink: list[SinkItem] = []

    answer = repeat("ab", _count(value, sink))

    assert type(answer) is ConcolicStr
    assert str.__str__(answer) == repeat("ab", value)
    assert answer.expression == form(count)
    assert answer.sink is sink
    # a count of either sign records no fork
    assert sink == []


def test_a_repeat_in_place_is_tracked() -> None:
    sink: list[SinkItem] = []
    text: Any = "ab"

    text *= _count(2, sink)

    assert type(text) is ConcolicStr
    assert (str.__str__(text), text.expression) == ("abab", ["*", "'ab'", "n"])


@SIDES
def test_a_split_of_a_repeat_is_built_by_steps(repeat: Repeat) -> None:
    sink: list[SinkItem] = []

    pieces: Any = repeat("ab,", _count(2, sink)).split(",")  # pyrefly: ignore[missing-attribute]

    # the solver cannot work the string out from the input's values, so Python's own list holds
    # its pieces, each step of the split a fork
    assert type(pieces) is list
    assert [str.__str__(piece) for piece in pieces] == ["ab", "ab", ""]
    assert len(sink) == 3 and all(isinstance(item, Branch) for item in sink)


@SIDES
def test_an_empty_str_is_plain_and_loses_nothing(repeat: Repeat) -> None:
    sink: list[SinkItem] = []

    answer = repeat("", _count(3, sink))

    assert type(answer) is str
    assert answer == ""
    assert sink == []


@pytest.mark.parametrize("value", [2, True])
@pytest.mark.parametrize(
    ("repeat", "name"), [(_on_the_right, "__rmul__"), (_on_the_left, "__mul__")]
)
def test_a_character_cvc5_cannot_hold_is_a_plain_answer_and_one_downgrade(
    value: int, repeat: Repeat, name: str
) -> None:
    sink: list[SinkItem] = []

    answer = repeat(PAST_CVC5, _count(value, sink))

    assert type(answer) is str
    assert answer == repeat(PAST_CVC5, value)
    assert sink == [Downgrade(name=name, site=ANY)]


@pytest.mark.parametrize("value", [2, True])
@pytest.mark.parametrize(
    ("repeat", "name"), [(_on_the_right, "__mul__"), (_on_the_left, "__rmul__")]
)
def test_a_tracked_str_by_a_tracked_count_stays_the_str_s_downgrade(
    value: int, repeat: Repeat, name: str
) -> None:
    sink: list[SinkItem] = []

    answer = repeat(ConcolicStr.made("ab", expression="s", sink=sink), _count(value, sink))

    assert type(answer) is str
    assert answer == repeat("ab", value)
    assert sink == [Downgrade(name=name, site=ANY)]


@SIDES
@pytest.mark.parametrize("value", [2, True])
@pytest.mark.parametrize("other", [["a"], ("a",), b"a"], ids=["list", "tuple", "bytes"])
def test_another_sequence_repeats_plain(other: Any, value: int, repeat: Repeat) -> None:
    sink: list[SinkItem] = []

    answer = repeat(other, _count(value, sink))

    assert type(answer) is type(other)
    assert answer == repeat(other, value)
    assert sink == []


@SIDES
@pytest.mark.parametrize("value", [2, True])
def test_a_float_multiplies_as_python_s(value: int, repeat: Repeat) -> None:
    answer = repeat(1.5, _count(value, []))

    assert float(answer) == repeat(1.5, value)  # pyrefly: ignore[bad-argument-type]


@SIDES
@pytest.mark.parametrize(
    ("other", "value"),
    [
        (None, 2),
        (None, True),
        ("ab", 2**64),
        ("", 2**64),
        (PAST_CVC5, 2**64),
        ("ab", 2**62),
        ("a", 2**62),
    ],
)
def test_a_refusal_is_python_s_error(other: Any, value: int, repeat: Repeat) -> None:
    sink: list[SinkItem] = []

    with pytest.raises(Exception) as raised:
        repeat(other, _count(value, sink))

    with pytest.raises(Exception) as plain:
        repeat(other, value)
    assert (type(raised.value), str(raised.value)) == (type(plain.value), str(plain.value))
    # Python raises for None itself, once both sides decline
    assert raised_by_target(raised.value) is (other is not None)
    assert sink == []


@SIDES
def test_a_str_subclass_is_read_as_the_text_it_holds(repeat: Repeat) -> None:
    sink: list[SinkItem] = []

    answer = repeat(Renamed("ab"), _count(2, sink))

    assert type(answer) is ConcolicStr
    assert str.__str__(answer) == "abab"
    assert "'ab'" in answer.expression


@SIDES
def test_a_str_subclass_with_its_own_repeat_answers_itself(repeat: Repeat) -> None:
    sink: list[SinkItem] = []

    assert repeat(Answers("ab"), _count(2, sink)) == repeat(Answers("ab"), 2) == "its own"


@SIDES
def test_a_str_subclass_that_declines_is_refused_as_python_refuses_it(repeat: Repeat) -> None:
    with pytest.raises(TypeError) as raised:
        repeat(Declines("ab"), _count(2, []))

    with pytest.raises(TypeError) as plain:
        repeat(Declines("ab"), 2)
    assert str(raised.value) == str(plain.value)
