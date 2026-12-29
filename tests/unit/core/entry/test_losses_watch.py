"""While an input that records loss runs is live, a watched call that loses a tracked value records
its run: each argument the watch was given, as it was given, the answer, and the callee's names."""

import contextlib
import functools
import re
import sys
import types
from collections.abc import Callable, Iterator

import pytest

from pyct.core.dicts.dicts import ConcolicDict
from pyct.core.entry import losses, watch
from pyct.core.entry.recorded import MOST_RUNS
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation.branch import (
    Callee,
    Changed,
    Downgrade,
    GoingIn,
    LossKind,
    LossRun,
    SinkItem,
    Site,
)
from pyct.core.lists.lists import ConcolicList
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr


@pytest.fixture(autouse=True)
def no_call_open() -> None:
    watch.forget()


@contextlib.contextmanager
def live(*, recording: bool = True) -> Iterator[list[SinkItem]]:
    """A live input whose sink is the list yielded, its loss runs recorded with ``recording``."""
    sink: list[SinkItem] = []
    if recording:
        losses.start(sink)
    try:
        yield sink
    finally:
        losses.forget()


def runs(sink: list[SinkItem]) -> list[LossRun]:
    return [item for item in sink if isinstance(item, LossRun)]


def here() -> int:
    """The line after the one that called this."""
    return sys._getframe(1).f_lineno + 1


def counted(items: list[object]) -> int:
    """A Python function outside the target's package, which reads its list as it is."""
    items.append(0)
    return len(items)


def boxed_first(value: int, turn: int) -> int | None:
    """None for each turn before the last a site writes its arguments for, then plain data,
    without reading ``value``."""
    return None if turn < MOST_RUNS - 1 else turn


def test_a_watched_call_s_loss_records_its_arguments_its_answer_and_its_callee() -> None:
    with live() as sink:
        x = ConcolicInt.made(3, expression="x", sink=sink)
        line = here()
        written = answer(called(bin)(given(x)), "bin")

    assert written == "0b11"
    [run] = runs(sink)
    assert run == LossRun(
        Site(__file__, line, 18),
        "bin",
        LossKind.CALL,
        (GoingIn("arg1", "3", tracked=True),),
        (Changed("answer", '"0b11"'),),
        Callee("builtins", "bin"),
    )


def test_a_python_callee_is_named_with_its_code_s_place_and_its_arguments_as_given() -> None:
    with live() as sink:
        items: list[object] = [ConcolicInt.made(3, expression="x", sink=sink)]
        _ = answer(called(counted)(given(items)), "counted")

    [run] = runs(sink)
    assert run.going_in == (GoingIn("arg1", "[3]", tracked=False),)
    assert run.changed == (Changed("answer", "2"),)
    code = counted.__code__
    assert run.callee == Callee(__name__, "counted", code.co_filename, code.co_firstlineno)


def test_a_method_written_in_c_is_named_by_its_class() -> None:
    with live() as sink:
        x = ConcolicInt.made(3, expression="x", sink=sink)
        _ = answer(called(str.zfill)(given("7"), given(x)), "str.zfill")

    [run] = runs(sink)
    assert run.callee == Callee("builtins", "str.zfill")
    assert [each.value for each in run.going_in] == ['"7"', "3"]


def test_a_bound_method_s_run_records_its_receiver_first() -> None:
    alphabet = "abcdef"
    with live() as sink:
        c = ConcolicStr.made("c", expression="c", sink=sink)
        found = answer(called(alphabet.index)(given(c)), "index")

    assert found == 2
    [run] = runs(sink)
    assert run.going_in == (
        GoingIn("arg1", '"abcdef"', False),
        GoingIn("arg2", '"c"', True),
    )
    assert run.callee == Callee("builtins", "str.index")


def test_a_class_receiver_s_run_leaves_the_class_out() -> None:
    with live() as sink:
        text = ConcolicStr.made("0x1p3", expression="text", sink=sink)
        number = answer(called(float.fromhex)(given(text)), "fromhex")

    assert number == 8.0
    [run] = runs(sink)
    assert run.going_in == (GoingIn("arg1", '"0x1p3"', tracked=True),)
    assert run.callee == Callee("builtins", "float.fromhex")


def test_a_call_site_writes_its_arguments_for_its_first_calls_alone() -> None:
    with live() as sink:
        for each in range(MOST_RUNS + 2):
            x = ConcolicInt.made(each, expression="x", sink=sink)
            _ = answer(called(bin)(given(x)), "bin")

    assert [run.going_in[0].value for run in runs(sink)] == [str(each) for each in range(MOST_RUNS)]


def test_an_argument_that_is_not_plain_json_records_no_run() -> None:
    with live() as sink:
        x = ConcolicInt.made(3, expression="x", sink=sink)
        _ = answer(called(isinstance)(given(x), given(int)), "isinstance")

    assert runs(sink) == []


def test_with_the_recording_off_a_watched_loss_records_no_run() -> None:
    with live(recording=False) as sink:
        x = ConcolicInt.made(3, expression="x", sink=sink)
        _ = answer(called(bin)(given(x)), "bin")

    assert runs(sink) == []
    assert len(sink) == 1


def test_an_answer_no_version_stands_for_is_recorded_once_for_each_call() -> None:
    with live() as sink:
        x = ConcolicInt.made(3, expression="x", sink=sink)
        for turn in range(MOST_RUNS):
            # None for the first calls, then plain data, all of one site and callee
            _ = answer(called(boxed_first)(given(x), given(turn)), "boxed_first")

    recorded = [(run.unfit, len(run.going_in)) for run in runs(sink)]
    # one run for each None, as each call is another by its `turn`, then the plain answer's own
    assert recorded == [("None", 1), ("None", 1), (None, 2)]


def test_a_bound_method_of_a_receiver_json_cannot_hold_records_a_run_with_no_values() -> None:
    with live() as sink:
        x = ConcolicInt.made(3, expression="x", sink=sink)
        held = answer(called({1, 2}.__contains__)(given(x)), "__contains__")

    assert held is False
    [run] = runs(sink)
    assert run.going_in == ()
    assert run.callee == Callee("builtins", "set.__contains__")


def test_an_operation_and_a_function_are_each_named_once() -> None:
    assert losses.operation_callee(ConcolicInt, "__pow__") is losses.operation_callee(
        ConcolicInt, "__pow__"
    )
    assert losses.callee_of(counted) is losses.callee_of(counted)


def test_a_method_of_a_c_type_that_names_its_class_keeps_its_receiver() -> None:
    pattern = re.compile(" ")

    # Python's own type of the method is the one every such method has, or a subtype of it
    assert isinstance(pattern.sub, types.BuiltinMethodType)
    assert losses.receivers_of(pattern.sub) == [pattern]


def test_a_regex_method_whose_receiver_json_cannot_hold_records_a_run_with_no_values() -> None:
    pattern = re.compile(" ")
    with live() as sink:
        s = ConcolicStr.made("a b", "s", sink)
        written = answer(called(pattern.sub)(given("-"), given(s)), "sub")

    assert written == "a-b"
    [run] = runs(sink)
    assert run.going_in == ()
    assert run.callee == Callee("re", "Pattern.sub")


def joined(sep: str, s: str, maxsplit: int = 0) -> str:
    """A Python function outside the target's package, with a parameter a call can name."""
    return sep.join(s.split(",", maxsplit or -1))


def test_a_watched_call_records_each_constant_and_keyword_name_in_its_place() -> None:
    with live() as sink:
        s = ConcolicStr.made("x,y", "s", sink)
        n = ConcolicInt.made(1, expression="n", sink=sink)
        answer(called(joined, ((1, ";"),), ("maxsplit",))(";", given(s), maxsplit=given(n)), "j")
        answer(called(joined, ((1, ";"), (3, 1)), ("maxsplit",))(";", given(s), maxsplit=1), "j")

    first, second = runs(sink)
    assert first.going_in == (
        GoingIn("arg1", '";"', tracked=False),
        GoingIn("arg2", '"x,y"', tracked=True),
        GoingIn("arg3", "1", tracked=True, keyword="maxsplit"),
    )
    # a constant after the last tracked argument is recorded too
    assert second.going_in == (
        GoingIn("arg1", '";"', tracked=False),
        GoingIn("arg2", '"x,y"', tracked=True),
        GoingIn("arg3", "1", tracked=False, keyword="maxsplit"),
    )


def appended(first: object, items: list[int]) -> None:
    """A Python function outside the target's package, which adds to its list through the base
    type, so pyct does not follow the change."""
    list.append(items, 0)


def test_a_changed_list_after_a_constant_is_recorded_under_its_own_name() -> None:
    with live() as sink:
        items = ConcolicList.made([3], "items", sink)
        answer(called(appended, ((1, 7),))(7, given(items)), "appended")

    [run] = runs(sink)
    assert run.going_in == (
        GoingIn("arg1", "7", tracked=False),
        GoingIn("arg2", "[3]", tracked=True),
    )
    assert run.changed == (Changed("answer", "null"), Changed("arg2", "[3, 0]"))


def told(s: str, constant: object) -> str:
    """A Python function outside the target's package, which gives a plain answer."""
    return "y"


@pytest.mark.parametrize("constant", [..., 2j, b"a"], ids=["ellipsis", "complex", "bytes"])
def test_a_constant_json_cannot_hold_leaves_the_call_with_no_values_recorded(
    constant: object,
) -> None:
    with live() as sink:
        s = ConcolicStr.made("x", "s", sink)
        items = ConcolicList.made([3], "items", sink)
        # before a changed list, and after the last tracked argument of a call that loses a value
        answer(called(appended, ((1, constant),))(constant, given(items)), "appended")
        written = answer(called(told, ((2, constant),))(given(s), constant), "told")

    # both calls record their loss and neither raises; the one that changed a list records a run
    # with no values, the other none
    assert {each.name for each in sink if isinstance(each, Downgrade)} == {"appended", "told"}
    assert [(run.name, run.going_in) for run in runs(sink)] == [("appended", ())]
    assert written == "y"


def test_a_keyword_call_whose_receiver_is_not_kept_records_a_run_with_no_values() -> None:
    # a compiled pattern is not JSON, so no value going in is kept, the keyword one included
    pattern = re.compile(",")
    with live() as sink:
        s = ConcolicStr.made("x,y", "s", sink)
        n = ConcolicInt.made(1, expression="n", sink=sink)
        answer(called(pattern.split, (), ("maxsplit",))(given(s), maxsplit=given(n)), "p.split")

    # the run says the function was called, and is not asked about
    [run] = runs(sink)
    assert run.going_in == ()
    assert run.changed == (Changed("answer", '["x", "y"]'),)
    assert run.callee == Callee("re", "Pattern.split")
    assert [each.name for each in sink if isinstance(each, Downgrade)] == ["p.split"]


def grown(items: list[int], other: object) -> int:
    """A Python function outside the target's package, which adds to its list through the base
    type, so pyct does not follow the change."""
    list.append(items, 0)
    return 7


def filled(entries: dict[str, int], other: object) -> int:
    """`grown` for a dict."""
    dict.__setitem__(entries, "z", 0)
    return 7


def changing(kind: str, sink: list[SinkItem]) -> tuple[Callable[..., int], object, str]:
    """The function that adds to a tracked list or dict, that list or dict, and its name in the
    function's parameters."""
    if kind == "list":
        return grown, ConcolicList.made([3], "xs", sink), "items"
    return filled, ConcolicDict.made({"a": 1}, "d", sink), "entries"


@pytest.mark.parametrize("kind", ["list", "dict"])
@pytest.mark.parametrize("order", ["after", "before"])
@pytest.mark.parametrize("passed", ["by position", "by keyword"])
def test_a_changed_container_beside_an_argument_not_kept_records_a_run_with_no_values(
    kind: str, order: str, passed: str
) -> None:
    with live() as sink:
        function, container, name = changing(kind, sink)
        # "before" passes the argument that is not kept first, which takes both by keyword
        by_name = {name: container, "other": object()}
        if order == "before":
            by_name = dict(reversed(by_name.items()))
        if passed == "by keyword":
            watched = called(function, (), tuple(by_name))
            got = answer(watched(**{key: given(value) for key, value in by_name.items()}), "f")
        elif order == "after":
            got = answer(called(function)(given(container), given(object())), "f")
        else:
            swapped = functools.partial(lambda f, other, held: f(held, other), function)
            got = answer(called(swapped)(given(object()), given(container)), "f")

    assert got == 7
    assert len(container) == 2  # pyrefly: ignore[bad-argument-type]
    [run] = runs(sink)
    assert (run.going_in, run.changed) == ((), (Changed("answer", "7"),))
    # the loss, by the name the call writes, and the change, by its callee's
    assert "f" in {each.name for each in sink if isinstance(each, Downgrade)}


def test_a_changed_dict_beside_kept_arguments_records_each_of_them() -> None:
    with live() as sink:
        entries = ConcolicDict.made({"a": 1}, "d", sink)
        answer(called(filled)(given(entries), given(2)), "filled")

    [run] = runs(sink)
    assert [each.name for each in run.going_in] == ["arg1", "arg2"]
    assert run.changed == (Changed("answer", "7"), Changed("arg1", '{"a": 1, "z": 0}'))


def test_a_change_past_the_calls_the_site_writes_for_records_no_run() -> None:
    with live() as sink:
        tracked = ConcolicList.made([3], "items", sink)
        # one call site: its first calls take plain lists and lose nothing
        for items in [[3]] * MOST_RUNS + [tracked]:
            answer(called(grown)(given(items), given(0)), "grown")

    # the change is named, and no run: the arguments were not written, which says nothing about
    # whether JSON could hold them
    assert {each.name for each in sink if isinstance(each, Downgrade)} == {"grown"}
    assert runs(sink) == []
