"""A watched call whose answer is not plain data records its run under the call's name, the
function with each fixed argument written in and ``_`` for each tracked one, with the tracked
values going in; a call pyct cannot write down records that it has neither."""

import copyreg
import enum
import functools
import io
import re
from collections.abc import Callable
from decimal import Decimal
from typing import Self

import pytest

from pyct.core.entry import losses
from pyct.core.entry.recorded import MOST_RUNS, MOST_VALUE
from pyct.core.entry.watch import answer, called, given
from pyct.core.foundation.branch import GoingIn, LossRun, SinkItem
from pyct.core.strs.strs import ConcolicStr
from tests.unit.core.entry.test_losses_watch import live, no_call_open, runs

__all__ = ["no_call_open"]


def tracked(value: str, name: str, sink: list[SinkItem]) -> ConcolicStr:
    return ConcolicStr.made(value, name, sink)


def recorded(call: Callable[[ConcolicStr], object]) -> LossRun:
    """The one run of a call on a tracked str ``s``."""
    with live() as sink:
        call(tracked("xaab", "s", sink))
    [run] = runs(sink)
    return run


S = (GoingIn("arg1", '"xaab"', tracked=True),)


def unfit(sink: list[SinkItem]) -> list[LossRun]:
    return [run for run in runs(sink) if run.unfit is not None]


def test_a_call_with_no_fixed_argument_takes_both_values_in_order() -> None:
    re.purge()
    with live() as sink:
        p, s = tracked("a+b", "p", sink), tracked("aab", "s", sink)
        # the first call compiles the pattern, which forks on it, so only the second is judged
        for _ in range(2):
            found = answer(called(re.match)(given(p), given(s)), "re.match")

    assert found is not None
    [run] = unfit(sink)
    assert (run.call, run.unfit) == ("re.match(_, _)", "a Match")
    assert run.going_in == (
        GoingIn("arg1", '"a+b"', tracked=True),
        GoingIn("arg2", '"aab"', tracked=True),
    )


def test_a_constant_argument_is_written_in_and_none_is_told_apart() -> None:
    def call(s: ConcolicStr) -> None:
        answer(called(re.match, ((1, "a+b"),))("a+b", given(s)), "re.match")

    run = recorded(call)
    assert (run.call, run.unfit, run.going_in) == ("re.match('a+b', _)", "None", S)


def test_a_constant_after_the_last_tracked_argument_is_written_in() -> None:
    def call(s: ConcolicStr) -> None:
        answer(called(found_nothing, ((2, "xa+b"),))(given(s), "xa+b"), "f")

    assert recorded(call).call == f"{__name__}.found_nothing(_, 'xa+b')"


def test_a_method_of_a_compiled_pattern_names_the_pattern_and_its_flags() -> None:
    pattern = re.compile("a+b")

    run = recorded(lambda s: answer(called(pattern.match)(given(s)), "match"))

    assert run.call == "re.Pattern.match(re._compile('a+b', 32), _)"
    assert (run.unfit, run.going_in) == ("None", S)


def test_a_method_written_through_its_class_shares_the_bound_method_s_name() -> None:
    pattern = re.compile("a+b")

    run = recorded(lambda s: answer(called(re.Pattern.match)(given(pattern), given(s)), "match"))

    assert run.call == "re.Pattern.match(re._compile('a+b', 32), _)"


@pytest.mark.parametrize(
    "patterns",
    [
        pytest.param(("a" * 300 + "b", "a" * 300 + "c"), id="one first 300 characters"),
        pytest.param(("a+b", re.compile("a+b", re.IGNORECASE)), id="a flag apart"),
    ],
)
def test_two_compiled_patterns_never_share_a_name(patterns: tuple[str, object]) -> None:
    names = []
    for each in patterns:
        pattern = re.compile(each)
        run = recorded(lambda s, p=pattern: answer(called(p.match)(given(s)), "match"))
        flags = int(pattern.flags)
        assert run.call == f"re.Pattern.match(re._compile({pattern.pattern!r}, {flags}), _)"
        names.append(run.call)

    assert names[0] != names[1]


def test_keywords_are_named_in_the_order_of_their_names_as_the_values_are() -> None:
    with live() as sink:
        p, s = tracked("a", "p", sink), tracked("b", "s", sink)
        answer(
            called(found_nothing, (), ("string", "pattern"))(string=given(s), pattern=given(p)), "f"
        )
        answer(
            called(re.match, ((1, "a"), (3, 2)), ("string", "flags"))(
                "a", string=given(s), flags=2
            ),
            "m",
        )

    first, second = unfit(sink)
    assert first.call == f"{__name__}.found_nothing(pattern=_, string=_)"
    assert first.going_in == (
        GoingIn("arg1", '"a"', tracked=True, keyword="pattern"),
        GoingIn("arg2", '"b"', tracked=True, keyword="string"),
    )
    assert second.call == "re.match('a', flags=2, string=_)"


def test_a_flag_is_written_as_its_enum() -> None:
    run = recorded(
        lambda s: answer(called(re.match, ((1, "b"),))("b", given(s), given(re.I)), "re.match")
    )

    assert run.call == "re.match('b', _, re.RegexFlag(2))"


def test_a_list_that_holds_a_tracked_value_goes_in_as_one() -> None:
    with live() as sink:
        s = tracked("a", "s", sink)
        items = [s, "b"]
        answer(called(io.StringIO().writelines)(given(items)), "writelines")
        answer(called(found_nothing)(given(items), given(("c", b"d", {1}))), "found_nothing")

    unwritable, written = runs(sink)
    assert (unwritable.call, unwritable.going_in) == (None, ())
    assert written.call == f"{__name__}.found_nothing(_, ('c', b'd', {{1}}))"
    assert written.going_in == (GoingIn("arg1", '["a", "b"]', tracked=False),)


def found_nothing(*_: object, **__: object) -> None:
    """A Python function outside the target's package, which answers None."""


class Held:
    """An object that holds others, whose own methods pyct must not run."""

    ran: list[str] = []

    def __init__(self) -> None:
        self.holds = [object()]

    def find(self, _: str) -> None:
        return None

    def __repr__(self) -> str:
        Held.ran.append("repr")
        return "Held()"

    def __reduce__(self) -> tuple[type, tuple[()]]:
        Held.ran.append("reduce")
        return Held, ()

    def __reduce_ex__(self, protocol: object) -> tuple[type, tuple[()]]:
        Held.ran.append("reduce_ex")
        return Held, ()


def reduce_held(_: Held) -> tuple[type, tuple[()]]:
    Held.ran.append("registered")
    return Held, ()


def test_an_object_pyct_cannot_write_down_records_no_name_and_runs_none_of_its_code() -> None:
    Held.ran.clear()
    copyreg.pickle(Held, reduce_held)
    try:
        run = recorded(lambda s: answer(called(Held().find)(given(s)), "find"))
    finally:
        del copyreg.dispatch_table[Held]

    assert (run.call, run.going_in, run.unfit) == (None, (), "None")
    assert run.callee is not None
    assert Held.ran == []


def test_a_reducer_registered_over_the_standard_one_is_not_run() -> None:
    before = copyreg.dispatch_table[re.Pattern]
    copyreg.dispatch_table[re.Pattern] = reduce_held  # pyrefly: ignore[unsupported-operation]
    Held.ran.clear()
    pattern = re.compile("a+b")
    try:
        run = recorded(lambda s: answer(called(pattern.match)(given(s)), "match"))
    finally:
        copyreg.dispatch_table[re.Pattern] = before

    assert run.call == "re.Pattern.match(re._compile('a+b', 32), _)"
    assert Held.ran == []


class Text(str):
    """A str of the target's own."""


ENDLESS: list[object] = []
ENDLESS.append(ENDLESS)


@pytest.mark.parametrize(
    "fixed",
    [
        pytest.param(Text("a"), id="a str subclass"),
        pytest.param(object(), id="an object"),
        pytest.param([1, object()], id="a list that holds an object"),
        pytest.param("a" * MOST_VALUE, id="a name past the limit"),
        pytest.param(ENDLESS, id="a list that holds itself"),
        pytest.param(int | str, id="a reducer that takes more than plain data"),
    ],
)
def test_a_fixed_argument_pyct_cannot_write_down_gives_no_name(fixed: object) -> None:
    run = recorded(lambda s: answer(called(found_nothing)(given(s), given(fixed)), "f"))

    assert (run.call, run.going_in, run.unfit) == (None, (), "None")


def test_a_tracked_value_past_the_limit_gives_no_name() -> None:
    with live() as sink:
        s = tracked("a" * MOST_VALUE, "s", sink)
        answer(called(found_nothing)(given(s)), "f")

    [run] = runs(sink)
    assert (run.call, run.going_in) == (None, ())


class Nothing:
    """A callable object outside the target's package, which answers None."""

    def __call__(self, _: str) -> None:
        return None


def local_function() -> Callable[[str], None]:
    return lambda _: None


@pytest.mark.parametrize(
    "callee",
    [
        pytest.param(local_function(), id="a function made in a function"),
        pytest.param(functools.partial(found_nothing, 1), id="a partial"),
        pytest.param(Nothing(), id="a callable object"),
    ],
)
def test_a_callee_one_name_cannot_tell_apart_gives_no_name(callee: Callable[..., object]) -> None:
    run = recorded(lambda s: answer(called(callee)(given(s)), "callee"))

    assert (run.call, run.going_in) == (None, ())


@functools.lru_cache
def cached(_: str) -> None:
    """A cached function outside the target's package."""


def test_a_cached_function_is_named_by_the_function_it_caches() -> None:
    run = recorded(lambda s: answer(called(cached)(given(s)), "cached"))

    assert run.call == f"{__name__}.cached(_)"


class Base:
    @classmethod
    def make(cls, _: str) -> Self:
        return cls()


class Sub(Base):
    pass


def test_a_class_method_called_through_a_subclass_names_the_class() -> None:
    names = [
        recorded(lambda s, owner=owner: answer(called(owner.make)(given(s)), "make")).call
        for owner in (Base, Sub)
    ]

    assert names == [f"{__name__}.Base.make(_)", f"{__name__}.Base.make({__name__}.Sub, _)"]


class Color(enum.Enum):
    RED = 1


def test_a_class_written_in_c_is_named() -> None:
    with live() as sink:
        answer(called(Decimal)(given(tracked("7", "s", sink))), "Decimal")

    assert [run.call for run in unfit(sink)] == ["decimal.Decimal(_)"]


def test_a_member_of_an_enum_with_no_int_or_str_value_gives_no_name() -> None:
    run = recorded(lambda s: answer(called(found_nothing)(given(s), given(Color.RED)), "f"))

    assert run.call is None


def test_each_different_call_of_a_site_records_its_run_and_a_repeat_none() -> None:
    with live() as sink:
        for seed in ("x", "x", "ab"):
            s = tracked(seed, "s", sink)
            answer(called(re.match, ((1, "a"),))("a", given(s)), "re.match")

    assert [(run.unfit, run.going_in[0].value) for run in runs(sink)] == [
        ("None", '"x"'),
        ("a Match", '"ab"'),
    ]


def test_a_call_past_the_first_starts_records_one_run_of_a_new_callee_with_no_name() -> None:
    with live() as sink:
        s = tracked("x", "s", sink)
        for callee in [found_nothing] * MOST_RUNS + [cached, cached]:
            answer(called(callee)(given(s)), "f")

    assert [(run.callee.qualname if run.callee else None, run.call) for run in runs(sink)] == [
        ("found_nothing", f"{__name__}.found_nothing(_)"),
        ("_lru_cache_wrapper", None),
    ]


def test_the_runs_of_calls_with_values_count_against_the_input_s_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one = recorded(lambda s: answer(called(found_nothing)(given(s)), "f"))
    monkeypatch.setattr(losses, "MOST_TEXT", losses.size(one) * 2)
    with live() as sink:
        for turn in range(MOST_RUNS):
            s = tracked(f"{turn}" * 100, "s", sink)
            answer(called(found_nothing)(given(s)), "f")

    assert 0 < len(runs(sink)) < MOST_RUNS


def test_a_list_the_call_changes_is_written_as_it_went_in() -> None:
    fixed = [1]

    run = recorded(lambda s: answer(called(fixed.append)(given(s)), "append"))

    assert fixed == [1, "xaab"]
    assert run.call == "builtins.list.append([1], _)"
