"""A version in use: each time a loss site calls its function in a live input that runs alone, the
version runs on the values going in, at the site, and on a match of their JSON texts the target
gets the real answer tracked with the version's term, with no downgrade. A mismatch, a raise or a
call past its time limit drops the version for the rest of the input, and the input carries the
drop after the run it failed on. Here at an operation pyct has not taught, through foundation's
slot, with versions set by hand."""

import contextlib
import enum
import inspect
import math
from collections.abc import Callable, Iterator

from pyct.core.entry import bound, calls_in_use, in_use, losses
from pyct.core.entry.going_in import Arguments
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse, VersionTimeLimitError
from pyct.core.entry.math_calls import ROUTERS
from pyct.core.entry.recorded import MOST_RUNS
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import (
    Branch,
    Callee,
    Downgrade,
    DropReason,
    Fact,
    LossRun,
    SinkItem,
    Site,
    VersionDrop,
)
from pyct.core.numbers.ints import ConcolicInt

type Version = Callable[..., object]

# the function `quarter`'s `pow` calls, as core names it
POW = Callee("builtins", "int.__pow__")


def quarter(n: int) -> int:
    return pow(n, 1, 4)


# the site of `pow(n, 1, 4)` in `quarter`
QUARTER = Site(__file__, inspect.getsourcelines(quarter)[1] + 1, 11)


class Marking(list[SinkItem]):
    """A sink that marks each fork as the tally does, as it comes."""

    def append(self, item: SinkItem, /) -> None:
        super().append(in_use.summed(item) if type(item) is Branch else item)


def by_four(n: int, other: int, mod: int) -> object:
    return n % 4


def capped(n: int, other: int, mod: int) -> object:
    q = n % 4
    if q > 2:
        q = 2
    return q


def squared(n: int, other: int, mod: int) -> object:
    return n * n


@contextlib.contextmanager
def using(version: Version, *, alone: bool = True, recording: bool = True) -> Iterator[Marking]:
    """A live input, int's `__pow__` in use with ``version``, whose sink is the list yielded, in a
    call that runs alone unless ``alone`` is False, its loss runs recorded with ``recording``."""
    VERSIONS_IN_USE[POW.name] = VersionInUse(version)
    sink = Marking()
    in_use.start()
    if recording:
        losses.start(sink, alone=alone)
    try:
        yield sink
    finally:
        losses.forget()
        in_use.forget()
        escapes.forget()
        VERSIONS_IN_USE.clear()


def tracked(value: int, sink: list[SinkItem]) -> ConcolicInt:
    return ConcolicInt.made(value, expression="n", sink=sink)


def downgrades(sink: list[SinkItem]) -> list[Downgrade]:
    return [item for item in sink if type(item) is Downgrade]


def drops(sink: list[SinkItem]) -> list[VersionDrop]:
    return [item for item in sink if type(item) is VersionDrop]


def forks(sink: list[SinkItem]) -> list[Branch]:
    return [item for item in sink if type(item) is Branch]


def test_a_match_hands_the_target_the_real_answer_tracked_with_the_version_s_term() -> None:
    with using(by_four) as sink:
        k = quarter(tracked(13, sink))

    assert type(k) is ConcolicInt
    assert (int.__int__(k), k.expression, k.sink) == (1, ["%", "n", 4], sink)
    assert downgrades(sink) == []
    assert drops(sink) == []


def test_a_fork_the_version_records_sits_at_the_site_and_is_marked() -> None:
    with using(capped) as sink:
        quarter(tracked(13, sink))

    [fork] = forks(sink)
    assert (fork.site, fork.expression, fork.taken, fork.summary) == (
        QUARTER,
        [">", ["%", "n", 4], 2],
        False,
        True,
    )


def test_a_later_fork_that_reads_the_version_s_term_is_marked() -> None:
    with using(by_four) as sink:
        k = quarter(tracked(13, sink))
        _ = bool(k == 7)
        _ = bool(tracked(1, sink) == 2)

    assert [(fork.expression, fork.summary) for fork in forks(sink)] == [
        (["==", ["%", "n", 4], 7], True),
        (["==", "n", 2], False),
    ]


def raising(n: int, other: int, mod: int) -> object:
    raise ValueError("no")


def late(n: int, other: int, mod: int) -> object:
    raise VersionTimeLimitError("a call ran past 0.5 s")


def nested(depth: int) -> tuple[object, ...]:
    """A tuple ``depth`` tuples deep, around a 1."""
    return (1,) if depth == 0 else (nested(depth - 1),)


def test_a_mismatch_a_raise_and_a_call_past_its_time_limit_each_drop_the_version() -> None:
    cases: list[tuple[Version, str, DropReason]] = [
        (squared, "169", DropReason.MISMATCH),
        (raising, "ValueError", DropReason.RAISED),
        (late, "", DropReason.TIMEOUT),
        # an answer with no JSON text, written as Python writes it, cut short
        (lambda *values: (3, 1), "(3, 1)", DropReason.MISMATCH),
        (lambda *values: tuple(range(99)), "(0, 1, 2, 3, 4, 5, ...)", DropReason.MISMATCH),
        (lambda *values: {(1, 2): 3}, "{(1, 2): 3}", DropReason.MISMATCH),
        (lambda *values: nested(8), "((((((...,),),),),),)", DropReason.MISMATCH),
    ]
    for version, got, reason in cases:
        with using(version) as sink:
            k = quarter(tracked(13, sink))

        assert (type(k), k) == (int, 1)
        assert [(each.name, each.site) for each in downgrades(sink)] == [("__pow__", QUARTER)]
        assert drops(sink) == [VersionDrop(QUARTER, POW.name, "1", got, reason, run=0)]


def test_a_dropped_version_is_not_used_again_in_the_input() -> None:
    calls: list[object] = []

    def counted(n: int, other: int, mod: int) -> object:
        calls.append(n)
        return squared(n, other, mod)

    with using(counted) as sink:
        first = quarter(tracked(13, sink))
        second = quarter(tracked(5, sink))

    assert (type(first), type(second)) == (int, int)
    assert calls == [13]
    assert len(downgrades(sink)) == 2
    assert len(drops(sink)) == 1


def test_the_run_a_version_drops_on_past_the_cap_is_recorded_before_its_drop() -> None:
    def small(n: int, other: int, mod: int) -> object:
        return n % 4 if n < 20 else -1

    with using(small) as sink:
        for each in range(MOST_RUNS):
            quarter(tracked(each, sink))
        quarter(tracked(21, sink))

    runs = [item for item in sink if type(item) is LossRun]
    assert len(runs) == MOST_RUNS + 1
    assert runs[-1].going_in[0].value == "21"
    [drop] = drops(sink)
    assert drop == VersionDrop(QUARTER, POW.name, "1", "-1", DropReason.MISMATCH, run=MOST_RUNS)
    assert sink.index(drop) > sink.index(runs[-1])


def test_a_version_that_reaches_a_call_of_its_own_function_does_not_call_itself() -> None:
    calls: list[object] = []

    def again(n: int, other: int, mod: int) -> object:
        calls.append(n)
        return quarter(n)

    with using(again) as sink:
        k = quarter(tracked(13, sink))

    assert calls == [13]
    assert (type(k), k) == (int, 1)
    assert len([item for item in sink if type(item) is LossRun]) == 1
    assert drops(sink) == []


class Level(enum.IntEnum):
    LOW = 1


def test_only_a_real_answer_of_an_exact_int_float_str_or_bool_is_tracked() -> None:
    lost = Downgrade(name="__pow__", site=QUARTER)
    with using(by_four) as sink:
        n = tracked(13, sink)
        member = calls_in_use.answered(lost, POW, Arguments((n, 1, 4)), Level.LOW)
        plain = calls_in_use.answered(lost, POW, Arguments((n, 1, 4)), 1)

    assert (member.got, member.drop) == (Level.LOW, None)
    assert type(member.got) is Level
    assert (type(plain.got), plain.drop) == (ConcolicInt, None)


def test_a_call_whose_values_going_in_were_not_kept_gets_the_real_answer() -> None:
    lost = Downgrade(name="__pow__", site=QUARTER)
    with using(squared) as sink:
        got = calls_in_use.answered(lost, POW, Arguments(), 1)

    assert (got.got, got.drop) == (1, None)
    assert drops(sink) == []


def test_a_call_that_does_not_run_alone_uses_no_version() -> None:
    with using(by_four, alone=False) as sink:
        k = quarter(tracked(13, sink))

    assert (type(k), k) == (int, 1)
    assert len(downgrades(sink)) == 1


def test_with_the_slot_empty_no_version_is_used() -> None:
    calls: list[object] = []

    def counted(n: int, other: int, mod: int) -> object:
        calls.append(n)
        return by_four(n, other, mod)

    with using(counted, recording=False) as sink:
        k = quarter(tracked(13, sink))

    assert (type(k), calls) == (int, [])
    assert len(downgrades(sink)) == 1


def test_a_match_still_escapes_the_walk_keys_handed_out() -> None:
    with using(by_four) as sink:
        key = ConcolicInt.made(13, expression=["key", "d", 0], sink=sink)
        escapes.handed_into(sink, key)
        k = quarter(key)
        escaped = escapes.has_escaped(key)

    assert type(k) is ConcolicInt
    assert escaped
    assert [item.expression for item in sink if type(item) is Fact] == [["==", ["key", "d", 0], 13]]
    assert downgrades(sink) == []


def test_a_drop_s_text_of_a_set_of_tracked_values_records_no_fork() -> None:
    def pair(n: int, other: int, mod: int) -> object:
        return frozenset({n, n + 1})

    with using(pair) as sink:
        quarter(tracked(13, sink))

    [drop] = drops(sink)
    assert drop.got == "frozenset({13, 14})"
    assert [fork for fork in forks(sink) if not fork.summary] == []


def recorded_by(part: Callable[[int], object]) -> list[SinkItem]:
    """Each fork, fact and downgrade an input records when int's `__pow__` is in use with a version
    that calls ``part`` on its receiver and gives the call's own answer."""

    def calling(n: int, other: int, mod: int) -> object:
        part(n)
        return by_four(n, other, mod)

    with using(calling) as sink:
        quarter(tracked(13, sink))
    return [each for each in sink if isinstance(each, Branch | Fact | Downgrade)]


def test_a_fact_the_version_s_truth_test_records_is_placed_at_the_site() -> None:
    def proven(n: int) -> None:
        length = bound.len(str(n))
        assert isinstance(length, int)
        if length >= 0:
            return

    [fact] = recorded_by(proven)
    assert type(fact) is Fact
    assert (fact.expression, fact.site) == ([">=", ["len", ["str", "n"]], 0], QUARTER)


def test_a_downgrade_through_math_in_the_version_is_placed_at_the_site() -> None:
    def logged(n: int) -> None:
        ROUTERS[id(math.log)](n)

    assert recorded_by(logged) == [Downgrade(name="log", site=QUARTER)]
