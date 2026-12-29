import functools
import sys
from collections.abc import Mapping

import pytest

from pyct.core.dicts.dicts import ConcolicDict
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import (
    Branch,
    Changed,
    Downgrade,
    DropReason,
    Fact,
    GoingIn,
    LossKind,
    LossRun,
    Site,
    VersionDrop,
)
from pyct.core.lists.lists import ConcolicList
from pyct.core.numbers.ints import ConcolicInt
from pyct.execution.tally import Tally
from pyct.results.record import DowngradeCount
from pyct.results.test_sides import JumpTest, Side
from tests.unit.core.dicts.test_dict_walk_keys import in_the_target
from tests.unit.core.dicts.test_dicts import decided, tracked
from tests.unit.interrupted import Interrupt, at_every_line

# the file the tally's own code comes from, as its frames name it
TALLY = str(sys.modules[Tally.__module__].__file__)
SITE = Site(file="t.py", line=3, col=7)
FORK = Branch(expression=["<", "x", 10], taken=True, site=SITE)


class Heard:
    """A watch that keeps what it was told, in order, as tuples a test can compare."""

    def __init__(self) -> None:
        self.told: list[tuple[object, ...]] = []

    def fork(self, branch: Branch) -> None:
        self.told.append(("fork", branch))

    def fact(self, fact: Fact) -> None:
        self.told.append(("fact", fact))

    def line(self, number: int) -> None:
        self.told.append(("line", number))

    def downgrade(
        self, name: str, site: Site, count: int, changed: tuple[int, ...], not_plain: bool
    ) -> None:
        self.told.append(("downgrade", name, count))

    def bound(self, note: str) -> None:
        self.told.append(("bound", note))

    def entered(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None:
        self.told.append(("entered", lines, branches))

    def went(self, line: int, to: int) -> None:
        self.told.append(("went", line, to))

    def side(self, side: Side) -> None:
        self.told.append(("side", side))

    def loss(self, run: LossRun) -> None:
        self.told.append(("loss", run))

    def drop(self, drop: VersionDrop) -> None:
        self.told.append(("drop", drop))


def test_a_tally_keeps_the_forks_in_call_order() -> None:
    other = Branch(expression=[">", "y", 0], taken=False, site=SITE)
    tally = Tally()

    tally.append(FORK)
    tally.append(other)

    assert tally.branches == [FORK, other]


def test_a_tally_collapses_consecutive_calls_of_one_name() -> None:
    tally = Tally()

    for name in ("__rshift__", "__rshift__", "__or__", "__rshift__"):
        tally.append(Downgrade(name=name, site=SITE))

    assert tally.counted() == (
        DowngradeCount(name="__rshift__", count=2, site=SITE),
        DowngradeCount(name="__or__", count=1, site=SITE),
        DowngradeCount(name="__rshift__", count=1, site=SITE),
    )


def test_a_tally_keeps_one_name_at_two_sites_apart() -> None:
    other = Site(file="t.py", line=4, col=8)
    tally = Tally()

    tally.append(Downgrade(name="__xor__", site=SITE))
    tally.append(Downgrade(name="__xor__", site=other))
    # an equal site is the same site, whether or not it is the same object
    tally.append(Downgrade(name="__xor__", site=Site(file="t.py", line=4, col=8)))

    assert tally.counted() == (
        DowngradeCount(name="__xor__", count=1, site=SITE),
        DowngradeCount(name="__xor__", count=2, site=other),
    )


def test_the_watch_hears_a_new_entry_for_a_new_site() -> None:
    heard = Heard()
    tally = Tally(heard)
    other = Site(file="t.py", line=4, col=8)

    tally.append(Downgrade(name="__xor__", site=SITE))
    tally.append(Downgrade(name="__xor__", site=other))

    assert heard.told == [("downgrade", "__xor__", 1), ("downgrade", "__xor__", 1)]


def test_a_fork_between_two_calls_of_one_name_does_not_split_them() -> None:
    tally = Tally()

    tally.append(Downgrade(name="__abs__", site=SITE))
    tally.append(FORK)
    tally.append(Downgrade(name="__abs__", site=SITE))

    # the count runs over the downgrades alone, as the line lists them
    assert tally.counted() == (DowngradeCount(name="__abs__", count=2, site=SITE),)


def test_a_tally_keeps_each_line_once() -> None:
    tally = Tally()

    tally.line(4)
    tally.line(5)

    assert tally.lines == {4, 5}


def test_a_sealed_tally_ignores_what_comes_after() -> None:
    tally = Tally()
    tally.append(FORK)
    tally.seal()

    tally.append(FORK)
    tally.append(Downgrade(name="__str__", site=SITE))

    assert tally.branches == [FORK]
    assert tally.counted() == ()


def test_the_watch_hears_each_fact_as_it_happens() -> None:
    heard = Heard()
    tally = Tally(heard)

    tally.line(2)
    tally.append(Downgrade(name="__abs__", site=SITE))
    tally.append(FORK)
    tally.append(Downgrade(name="__abs__", site=SITE))
    tally.append(Downgrade(name="__neg__", site=SITE))

    # a count of 1 starts an entry; a higher count means the last entry grew
    assert heard.told == [
        ("line", 2),
        ("downgrade", "__abs__", 1),
        ("fork", FORK),
        ("downgrade", "__abs__", 2),
        ("downgrade", "__neg__", 1),
    ]


def test_a_sealed_tally_tells_the_watch_nothing() -> None:
    heard = Heard()
    tally = Tally(heard)
    tally.seal()

    tally.append(FORK)
    tally.append(Downgrade(name="__str__", site=SITE))

    assert heard.told == []


def test_a_line_seen_before_is_not_told_again() -> None:
    heard = Heard()
    tally = Tally(heard)

    tally.line(4)
    tally.line(4)

    assert heard.told == [("line", 4)]


def test_a_side_reaches_the_watch_only_the_first_time() -> None:
    # two code objects can report one side, as a lambda in a `finally` body's two copies does
    heard = Heard()
    tally = Tally(heard)
    side = Side(JumpTest("f", 1, 2, 4, from_end=0, at_place=1), jumped=True)

    tally.side(side)
    tally.side(side)

    assert heard.told == [("side", side)]
    assert tally.reach().sides == {side}


def test_an_alarm_between_a_downgrade_s_steps_leaves_the_tally_readable() -> None:
    def trial(interrupt: Interrupt, at: int) -> None:
        tally = Tally()
        interrupt(functools.partial(tally.append, Downgrade(name="__abs__", site=SITE)))
        tally.append(Downgrade(name="__neg__", site=SITE))

        # the interrupted call may be lost, never the entries around it
        assert tally.counted()[-1] == DowngradeCount(name="__neg__", count=1, site=SITE), at

    at_every_line(TALLY, trial)


def test_a_tally_places_each_fact_after_the_forks_before_it_and_tells_the_watch() -> None:
    heard = Heard()
    tally = Tally(heard)
    decided = Fact([">", ["len", "d"], 0], True, SITE)

    tally.append(decided)
    tally.append(FORK)
    tally.append(decided)

    assert tally.branches == [FORK]
    assert tally.facts == [decided, Fact([">", ["len", "d"], 0], True, SITE, after=1)]
    assert heard.told == [("fact", tally.facts[0]), ("fork", FORK), ("fact", tally.facts[1])]


def test_a_fact_from_a_call_that_is_over_names_its_operation_in_the_live_call() -> None:
    over = Tally()
    over.seal()
    live = Tally()
    live.go_live()

    try:
        over.append(Fact(["!=", ["len", "d"], 0], True, SITE, lost_as="__iter__"))
    finally:
        live.seal()

    assert over.facts == [] and live.facts == []
    assert live.counted() == (DowngradeCount(name="__iter__", count=1, site=SITE),)


def test_a_fork_counts_as_recorded() -> None:
    tally = Tally()
    before = escapes.RECORDED[0]

    tally.append(FORK)

    # a watched call around the call that forked then adds no downgrade
    assert escapes.RECORDED[0] == before + 1


def test_a_fork_past_the_bound_counts_as_recorded() -> None:
    tally = Tally()
    tally.past_bound = True
    before = escapes.RECORDED[0]

    tally.append(FORK)

    # the fork is not kept, and the call still forked
    assert tally.branches == []
    assert escapes.RECORDED[0] == before + 1


def test_a_loss_named_in_the_live_call_counts_as_a_recorded_downgrade() -> None:
    over = Tally()
    over.seal()
    live = Tally()
    live.go_live()
    before = escapes.RECORDED[0]

    try:
        over.append(FORK)
    finally:
        live.seal()

    # a watched call around the call that took it then adds no second downgrade
    assert escapes.RECORDED[0] == before + 1


def test_a_dict_kept_from_a_call_that_is_over_names_each_check_once_in_the_live_call() -> None:
    over = Tally()
    kept = ConcolicDict.made({"a": 1, "b": 2}, "d", over)
    over.seal()
    live = Tally()
    live.go_live()

    try:
        for _ in kept:
            pass
        assert "a" in kept
    finally:
        live.seal()

    # each of the walk's three passes and the lookup, as the forks they were before the facts;
    # a place no check holds names nothing
    assert [(entry.name, entry.count) for entry in live.counted()] == [
        ("__iter__", 3),
        ("__contains__", 1),
    ]


def test_a_list_kept_from_a_call_that_is_over_names_each_decided_check_in_the_live_call() -> None:
    over = Tally()
    kept = ConcolicList.made([1, 2], "items", over)
    list(kept)
    over.seal()
    live = Tally()
    live.go_live()

    try:
        # the earlier call measured it: here the walk's passes and end and the truth test are
        # its decided checks, each named as the operation that took it, never a fact here
        for _ in kept:
            pass
        assert kept
    finally:
        live.seal()

    assert live.facts == [] and live.branches == []
    assert [(entry.name, entry.count) for entry in live.counted()] == [
        ("__iter__", 3),
        ("__bool__", 1),
    ]


def test_a_call_that_goes_live_forgets_the_walk_keys_handed_out_before() -> None:
    # a key an earlier call handed out is no key of this call's path, and is not kept alive
    config, sink = tracked({"a": 1})
    in_the_target("for k in config:\n    pass", config=config)

    live = Tally()
    live.go_live()
    escapes.lost(sink, Downgrade(name="gcd", site=Site("t.py", 1, 0)))
    live.seal()

    assert [part for part, _ in decided(sink) if isinstance(part, list)] == []


def test_a_tally_keeps_the_functions_entered_and_each_way_once() -> None:
    heard = Heard()
    tally = Tally(heard)

    tally.enter(frozenset({1, 2, 3}), {2: frozenset({3, 1})})
    tally.went(2, 3)
    tally.went(2, 3)
    tally.enter(frozenset({5, 6}), {})

    assert heard.told == [
        ("entered", frozenset({1, 2, 3}), {2: frozenset({3, 1})}),
        ("went", 2, 3),
        ("entered", frozenset({5, 6}), {}),
    ]
    reach = tally.reach()
    assert reach.function_lines == {1, 2, 3, 5, 6}
    assert reach.branches == {2: {1, 3}}
    assert reach.went == {(2, 3)}


def test_a_tally_with_no_watch_keeps_what_the_call_reached() -> None:
    tally = Tally()

    tally.enter(frozenset({1, 2}), {})
    tally.went(1, 2)

    assert tally.reach().went == {(1, 2)}


RUN = LossRun(
    SITE,
    "__pow__",
    LossKind.OPERATION,
    (GoingIn("arg1", "1", tracked=True),),
    (Changed("answer", "2"),),
)


def test_a_tally_keeps_each_recorded_run_of_a_loss_site_and_tells_the_watch() -> None:
    heard = Heard()
    tally = Tally(heard)

    tally.append(FORK)
    tally.append(RUN)

    assert tally.losses == [RUN]
    assert tally.branches == [FORK]
    assert heard.told == [("fork", FORK), ("loss", RUN)]


def test_a_sealed_tally_keeps_no_run_and_names_no_loss_for_one() -> None:
    live, over = Tally(), Tally()
    live.go_live()
    over.sealed = True

    over.append(RUN)

    assert (over.losses, live.losses, live.counted()) == ([], [], ())
    live.seal()


def test_the_loss_runs_record_into_the_tally_from_its_going_live_until_its_seal() -> None:
    tally = Tally()

    def quarter(n: int) -> object:
        return pow(ConcolicInt.made(n, expression="n", sink=tally), 1, 4)

    quarter(1)
    tally.go_live(losses_on=True)
    quarter(2)
    tally.seal()
    quarter(3)

    assert [run.going_in[0].value for run in tally.losses] == ["2"]


DROP = VersionDrop(SITE, "builtins.int.__pow__", "2", "3", DropReason.MISMATCH)


def test_a_tally_keeps_each_dropped_version_and_tells_the_watch() -> None:
    heard = Heard()
    tally = Tally(heard)

    tally.append(RUN)
    tally.append(DROP)

    assert tally.drops == [DROP]
    assert heard.told == [("loss", RUN), ("drop", DROP)]


def test_a_sealed_tally_keeps_no_drop_and_names_no_loss_for_one() -> None:
    live, over = Tally(), Tally()
    live.go_live()
    over.sealed = True

    over.append(DROP)

    assert (over.drops, live.drops, live.counted()) == ([], [], ())
    live.seal()


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        pytest.param((True, True), True, id="every call not plain"),
        pytest.param((True, False), False, id="plain after"),
        pytest.param((False, True), False, id="plain before"),
    ],
)
def test_an_entry_is_not_plain_only_while_every_call_it_counts_is(
    calls: tuple[bool, ...], expected: bool
) -> None:
    tally = Tally()

    for not_plain in calls:
        tally.append(Downgrade("f", SITE, not_plain=not_plain))

    [entry] = tally.counted()
    assert (entry.count, entry.not_plain) == (len(calls), expected)


@pytest.mark.parametrize(("not_plain", "counted"), [(True, 0), (False, 1)])
def test_a_note_from_a_call_that_is_over_counts_as_nothing_recorded(
    not_plain: bool, counted: int
) -> None:
    over, live = Tally(), Tally()
    over.seal()
    live.go_live()
    before = escapes.RECORDED[0]

    over.append(Downgrade("f", SITE, not_plain=not_plain))
    recorded = escapes.RECORDED[0] - before
    live.seal()

    # the line still names it, and a live call's own count of a plain one goes with it
    assert [entry.name for entry in live.counted()] == ["f"]
    assert (recorded > 0) is bool(counted)
