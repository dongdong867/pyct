"""The simple defaults of a target inside wrappers, filled only when each wrapper takes them."""

import functools
import inspect
from collections.abc import Callable

from pyct.run.defaults import with_defaults
from pyct.run.isolation import Isolation
from pyct.run.run import run
from pyct.run.setup import Setup
from pyct.run.target import Target
from tests.unit.run.test_defaults import Unread, target_of


def open_to_all[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """A decorator whose wrapper takes any argument and passes each on."""

    @functools.wraps(fn)
    def inner(*args: P.args, **kwargs: P.kwargs) -> R:
        return fn(*args, **kwargs)

    return inner


def checked(value: str, strict: bool = False) -> str:
    if value == "abc":
        return "match"
    return "strict" if strict else "loose"


def by_place(a: int, c: int = 0, /) -> None:
    """A function whose default a call passes by position."""


@functools.wraps(checked)
def narrow(value: str) -> str:
    return checked(value)


@functools.wraps(by_place)
def one_place(a: int, **more: object) -> None:
    """Takes any name, and one position."""


@functools.wraps(by_place)
def any_places(*places: int) -> None:
    """Takes every position, and no name."""


@functools.wraps(checked)
def none_by_default(value: str, strict: bool | None = None) -> str:
    if strict is None:
        strict = True
    return checked(value, strict)


@functools.wraps(checked)
def zero_by_default(value: str, strict: int = 0) -> str:
    return checked(value, bool(strict))


@functools.wraps(checked)
def same_default(value: str, strict: bool = False) -> str:
    return checked(value, strict)


@functools.wraps(checked)
def always_asks(value: str, strict: bool) -> str:
    return checked(value, strict)


def after_a_gap(a: int, b: tuple[int, ...] = (), c: int = 0, /) -> None:
    """A function whose last default needs a value for the one before it."""


@functools.wraps(after_a_gap)
def other_gap(a: int, b: tuple[int, ...] | None = None, c: int = 0, /) -> None:
    """Gives the skipped parameter a default of its own."""


passes_all = open_to_all(checked)
open_over_narrow = open_to_all(narrow)
cached = functools.cache(checked)
cached_narrow = functools.cache(narrow)


def looped(value: str, strict: bool = False) -> None:
    """A function that says it wraps itself."""


LOOPED = Target(
    spec=f"{__name__}::looped", fn=looped, file=__file__, signature=inspect.signature(looped)
)
looped.__wrapped__ = looped  # type: ignore[attr-defined]


def own_target(fn: Callable[..., object]) -> Target:
    """A target for a callable of this module, its signature read as ``load_target`` reads it."""
    return Target(
        spec=f"{__name__}::{getattr(fn, '__name__', '')}",
        fn=fn,
        file=__file__,
        signature=inspect.signature(fn),
    )


def test_a_wrapper_s_default_is_filled_only_when_the_wrapper_takes_its_name() -> None:
    assert with_defaults(own_target(narrow), {"value": "a"}) == {"value": "a"}
    assert with_defaults(own_target(passes_all), {"value": "a"}) == {"value": "a", "strict": False}


def test_a_wrapper_s_positional_only_default_is_filled_only_when_it_has_a_place() -> None:
    assert with_defaults(own_target(one_place), {"a": 1}) == {"a": 1}
    assert with_defaults(own_target(any_places), {"a": 1}) == {"a": 1, "c": 0}


def test_a_default_is_filled_only_when_each_wrapper_that_names_it_has_the_same_one() -> None:
    for fn in (none_by_default, zero_by_default, always_asks, open_to_all(none_by_default)):
        assert with_defaults(own_target(fn), {"value": "a"}) == {"value": "a"}, fn
    filled = with_defaults(own_target(same_default), {"value": "a"})
    assert filled == {"value": "a", "strict": False}


def test_a_default_after_a_gap_is_filled_only_when_the_wrapper_skips_to_the_same_value() -> None:
    assert with_defaults(own_target(open_to_all(after_a_gap)), {"a": 1}) == {"a": 1, "c": 0}
    assert with_defaults(own_target(other_gap), {"a": 1}) == {"a": 1}


def test_a_wrapper_s_branch_on_its_own_default_runs() -> None:
    target = own_target(none_by_default)

    result = run(target, {"value": "a"}, setup=Setup(isolation=Isolation.IN_PROCESS))

    # the code itself, since getsourcelines reads a wrapper as the function it wraps
    source, start = inspect.getsourcelines(none_by_default.__code__)
    turned_on = next(start + at for at, line in enumerate(source) if "strict = True" in line)
    assert turned_on in result.records[0].covered_lines
    assert result.records[0].args == {"value": "a"}


def test_a_target_whose_own_signature_python_cannot_read_takes_no_own_default() -> None:
    target = Target(
        spec=f"{__name__}::Unread",
        fn=Unread,
        file=__file__,
        signature=inspect.signature(Unread.__init__),
    )

    assert with_defaults(target, {"n": 1}) == {"n": 1}


def test_a_target_whose_wrappers_loop_takes_no_own_default() -> None:
    assert with_defaults(LOOPED, {"value": "a"}) == {"value": "a"}


def test_a_wrapper_that_takes_no_flag_runs_with_no_failing_input_under_an_open_one_too() -> None:
    for fn in (narrow, open_over_narrow, cached_narrow):
        result = run(own_target(fn), {"value": "a"}, setup=Setup(isolation=Isolation.FORK))

        assert [record.failure for record in result.records] == [None, None]
        assert [record.args for record in result.records] == [{"value": "a"}, {"value": "abc"}]


def test_a_cached_target_s_left_out_flag_forks_and_the_solver_turns_it_on() -> None:
    result = run(own_target(cached), {"value": "a"}, setup=Setup(isolation=Isolation.FORK))

    seeded = result.records[0]
    assert seeded.args == {"value": "a", "strict": False}
    assert [(fork.expression, fork.taken) for fork in seeded.forks] == [
        (["==", "value", "'abc'"], False),
        ("strict", False),
    ]
    assert any(record.args["strict"] is True for record in result.records[1:])
    assert all(record.failure is None for record in result.records)


def renames[R](fn: Callable[..., R]) -> Callable[..., R]:
    """A decorator whose wrapper gives the instance a name of its own."""

    @functools.wraps(fn)
    def inner(this: object, value: str, strict: bool = False) -> R:
        return fn(this, value, strict)

    return inner


def one_place_after_self[R](fn: Callable[..., R]) -> Callable[..., R]:
    """A decorator whose wrapper takes the instance and one more position."""

    @functools.wraps(fn)
    def inner(self: object, a: int, /) -> R:
        return fn(self, a)

    return inner


class Desk:
    """Methods under wrappers, each with a simple default of its own."""

    @open_to_all
    def opened(self, value: str, strict: bool = False) -> None: ...

    @functools.cache  # noqa: B019 - the wrapper under test
    def cached(self, value: str, strict: bool = False) -> None: ...

    @renames
    def renamed(self, value: str, strict: bool = False) -> None: ...

    @open_to_all
    def placed(self, a: int, c: int = 0, /) -> None: ...

    @open_to_all
    @one_place_after_self
    def one_placed(self, a: int, c: int = 0, /) -> None: ...

    @functools.cache  # noqa: B019 - the wrapper under test
    @one_place_after_self
    def cached_one_placed(self, a: int, c: int = 0, /) -> None: ...


FLAGGED = ("opened", "cached", "renamed")
ONE_PLACED = ("one_placed", "cached_one_placed")


def filled_both_ways(name: str, seed: dict[str, object]) -> list[dict[str, object]]:
    """What ``Desk``'s method takes beside its instance, when each input builds the instance and
    when the method is bound to one already."""
    built = target_of(Desk, getattr(Desk, name), inspect.signature(Desk))
    beside = dict(with_defaults(built, {"self": {}, **seed}))
    assert beside.pop("self") == {}
    return [beside, dict(with_defaults(own_target(getattr(Desk(), name)), seed))]


def test_a_wrapped_method_s_default_is_filled_whether_it_is_bound_or_not() -> None:
    flagged = {name: filled_both_ways(name, {"value": "a"}) for name in FLAGGED}

    assert flagged == dict.fromkeys(FLAGGED, [{"value": "a", "strict": False}] * 2)
    assert filled_both_ways("placed", {"a": 1}) == [{"a": 1, "c": 0}] * 2


def test_a_method_s_inner_wrapper_with_no_place_for_a_default_leaves_it_out() -> None:
    placed = {name: filled_both_ways(name, {"a": 1}) for name in ONE_PLACED}

    assert placed == dict.fromkeys(ONE_PLACED, [{"a": 1}] * 2)
