"""While an input that records loss runs is live, an operation pyct has not taught and a `math`
call it does not follow each record their first runs at their site: the values going in and the
answer."""

import contextlib
import math
import sys
import urllib.parse
from collections.abc import Iterator

from pyct.core.entry import losses, substitutes
from pyct.core.entry.going_in import written
from pyct.core.entry.recorded import MOST_RUNS, MOST_TEXT, MOST_VALUE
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
from pyct.core.numbers.bools import ConcolicBool
from pyct.core.numbers.floats import ConcolicFloat
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr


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


def value(text: str, tracked: bool, at: int) -> GoingIn:  # noqa: FBT001
    return GoingIn(f"arg{at}", text, tracked)


def test_an_operation_pyct_has_not_taught_records_its_values_going_in_and_its_answer() -> None:
    with live() as sink:
        n = ConcolicInt.made(2, expression="n", sink=sink)
        line = here()
        k = 13 >> n

    assert k == 3
    [run] = runs(sink)
    assert run == LossRun(
        Site(__file__, line, 12),
        "__rrshift__",
        LossKind.OPERATION,
        (value("2", True, 1), value("13", False, 2)),
        (Changed("answer", "3"),),
        Callee("builtins", "int.__rrshift__"),
    )


def test_a_reflected_operation_records_its_tracked_receiver_first() -> None:
    with live() as sink:
        n = ConcolicInt.made(2, expression="n", sink=sink)
        _ = 1 << n

    [run] = runs(sink)
    assert run.name == "__rlshift__"
    assert run.going_in == (value("2", True, 1), value("1", False, 2))
    assert run.changed == (Changed("answer", "4"),)


def test_a_method_records_its_arguments_after_its_receiver() -> None:
    with live() as sink:
        s = ConcolicStr.made("a\tb", expression="s", sink=sink)
        _ = s.expandtabs(4)

    [run] = runs(sink)
    assert (run.name, run.going_in) == (
        "expandtabs",
        (value('"a\\tb"', True, 1), value("4", False, 2)),
    )
    assert run.changed == (Changed("answer", '"a   b"'),)


def test_each_site_records_its_first_runs_alone() -> None:
    with live() as sink:
        for each in range(MOST_RUNS + 2):
            _ = 1 << ConcolicInt.made(each, expression="n", sink=sink)

    assert [run.going_in[0].value for run in runs(sink)] == [str(each) for each in range(MOST_RUNS)]


def test_a_second_name_at_a_site_records_nothing_there() -> None:
    with live() as sink:
        n = ConcolicInt.made(5, expression="n", sink=sink)
        for name in ("__rrshift__", "__rlshift__"):
            _ = getattr(n, name)(1)

    assert [run.name for run in runs(sink)] == ["__rrshift__"]


def test_a_value_that_is_not_plain_json_or_too_long_records_no_run() -> None:
    with live() as sink:
        n = ConcolicInt.made(5, expression="n", sink=sink)
        _ = n.to_bytes(2, "big")
        s = ConcolicStr.made("a" * MOST_VALUE, expression="s", sink=sink)
        _ = s.expandtabs()

    assert runs(sink) == []


def test_an_operation_on_a_tracked_list_records_no_run() -> None:
    with live() as sink:
        xs = ConcolicList.made([3, 1], expression="xs", sink=sink)
        _ = xs.copy()

    assert runs(sink) == []


def test_a_math_call_pyct_does_not_follow_records_its_arguments_and_its_answer() -> None:
    gcd = substitutes.call(math.gcd)
    with live() as sink:
        n = ConcolicInt.made(12, expression="n", sink=sink)
        line = here()
        answer = gcd(n, 8)

    assert answer == 4
    [run] = runs(sink)
    assert (run.site.line, run.name, run.kind) == (line, "gcd", LossKind.MATH)
    assert run.going_in == (value("12", True, 1), value("8", False, 2))


def test_an_exact_tuple_answer_records_its_items_as_a_json_array() -> None:
    modf = substitutes.call(math.modf)
    with live() as sink:
        _ = modf(ConcolicFloat.made(3.25, expression="x", sink=sink))

    [run] = runs(sink)
    assert run.changed == (Changed("answer", "[0.25, 3.0]"),)


def test_a_tuple_subclass_answer_records_no_run() -> None:
    answer = urllib.parse.urlsplit("http://a/b")
    with live() as sink:
        s = ConcolicStr.made("http://a/b", expression="s", sink=sink)
        lost = Downgrade("urlsplit", Site(__file__, here(), 0))
        _ = losses.call_lost(lost, written([], s), answer, urllib.parse.urlsplit)

    assert runs(sink) == []


def test_an_operation_s_run_names_its_type_s_method() -> None:
    with live() as sink:
        n = ConcolicInt.made(2, expression="n", sink=sink)
        s = ConcolicStr.made("a\tb", expression="s", sink=sink)
        _ = 13 >> n
        _ = s.expandtabs(4)

    assert [run.callee for run in runs(sink)] == [
        Callee("builtins", "int.__rrshift__"),
        Callee("builtins", "str.expandtabs"),
    ]


def test_a_bool_receiver_s_run_names_the_method_it_runs() -> None:
    with live() as sink:
        flag = ConcolicBool.made(True, expression=[">", "x", 0], sink=sink)
        _ = flag << 1

    [run] = runs(sink)
    assert run.name == "__lshift__"
    assert run.callee == Callee("builtins", "int.__lshift__")


def test_a_math_call_s_run_names_its_function() -> None:
    gcd = substitutes.call(math.gcd)
    with live() as sink:
        _ = gcd(ConcolicInt.made(12, expression="n", sink=sink), 8)

    [run] = runs(sink)
    assert run.callee == Callee("math", "gcd")


def test_with_the_recording_off_nothing_is_recorded() -> None:
    with live(recording=False) as sink:
        n = ConcolicInt.made(13, expression="n", sink=sink)
        _ = 13 >> n
        _ = substitutes.call(math.gcd)(n, 8)

    assert runs(sink) == []
    assert len(sink) == 2


def test_the_runs_share_what_the_input_s_recorded_runs_may_count() -> None:
    with live() as sink:
        n = ConcolicInt.made(13, expression="n", sink=sink)
        # the input's runs so far count all but 10 of what they may
        losses._LOSSES.text = MOST_TEXT - 10
        _ = 13 >> n

    assert runs(sink) == []


def test_a_value_s_keyword_counts_toward_its_run_s_size() -> None:
    def run(keyword: str | None) -> LossRun:
        going_in = (GoingIn("arg1", "1", tracked=True, keyword=keyword),)
        return LossRun(Site("m.py", 1, 0), "f", LossKind.CALL, going_in, ())

    assert losses.size(run("maxsplit")) == losses.size(run(None)) + len("maxsplit")


def test_no_input_live_records_nothing() -> None:
    sink: list[SinkItem] = []

    _ = 13 >> ConcolicInt.made(2, expression="n", sink=sink)

    assert runs(sink) == []
