"""A kept rewrite takes its condition's place only in a plan that holds it, on an input that holds
every name it reads, each an object where the rewrite reads its fields and plain otherwise, and
only when it runs and records its own fork there."""

import types
from collections.abc import Mapping

import pytest

from pyct.binding.annotations import Builds
from pyct.binding.bind import Seed
from pyct.binding.built import Built
from pyct.branches.plan import plan
from pyct.core.foundation.branch import Branch, Site
from pyct.execution.execute import ExecutionResult
from pyct.results.causes import Condition
from pyct.results.record import InputRecord
from pyct.rewrite.ask import RunRewrite
from pyct.rewrite.condition import HELD_COL, HELD_LINE, Rewrite, rewrite_code
from pyct.rewrite.kept import Kept
from pyct.rewrite.number import START, NumberRewrite, number_code, number_in
from tests.unit.rewrite.orders import Order

SITE = Site("m.py", 2, 7)
CONDITION = Condition(SITE, True)
FILE = "<rewrite m:2:7>"
# reads s alone beside o
REWRITE = rewrite_code('s == "1e-30"', ("s", "o"), FILE)


def kept() -> Kept:
    found = Kept()
    assert isinstance(REWRITE, Rewrite)
    found.keep(CONDITION, REWRITE)
    return found


def never(code: types.CodeType, args: Mapping[str, object]) -> ExecutionResult | str:
    raise AssertionError("the rewrite does not run")


def test_a_plan_that_does_not_hold_the_condition_takes_no_rewrite() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], True, SITE),))
    assert wanted is not None

    assert kept().reused(wanted, Seed.of({"s": "0"}), never) is None


def test_an_input_without_a_name_the_rewrite_reads_takes_no_rewrite() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None

    assert kept().reused(wanted, Seed.of({"t": "0"}), never) is None


def test_an_input_where_a_name_the_rewrite_reads_holds_an_object_takes_no_rewrite() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    origin = Seed.of({"s": [{"__class__": "m::Order"}]})

    assert kept().reused(wanted, origin, never) is None


def test_a_rewrite_that_does_not_run_or_records_no_fork_takes_no_place() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    origin = Seed.of({"s": "0"})

    assert kept().reused(wanted, origin, lambda *_: "cannot fork") is None
    assert kept().reused(wanted, origin, lambda *_: ExecutionResult(frozenset(), ())) is None


def test_a_rewrite_is_used_where_a_name_it_does_not_read_holds_an_object() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    origin = Seed.of({"s": "0", "o": {"__class__": "m::Order"}})
    handed: list[Mapping[str, object]] = []

    def run(code: types.CodeType, args: Mapping[str, object]) -> ExecutionResult:
        handed.append(dict(args))
        own = Branch(["==", "s", "'1e-30'"], False, Site(FILE, HELD_LINE, HELD_COL))
        return ExecutionResult(frozenset(), (own,))

    reused = kept().reused(wanted, origin, run)

    assert reused is not None
    assert reused.conditions == (CONDITION,)
    assert handed == [{"s": "0"}]


# llm-rewrite-hint-built-object-kept-only-where-the-input-holds-no-object
def test_an_input_where_a_hint_builds_a_name_the_rewrite_reads_takes_no_rewrite() -> None:
    rewrite = rewrite_code('order == None and s == "1e-30"', ("order", "s"), FILE)
    assert isinstance(rewrite, Rewrite)
    found = Kept()
    found.keep(CONDITION, rewrite)
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    origin = Seed.of({"order": {"code": "0"}, "s": "0"}, {"order": Builds(Order)})

    assert found.reused(wanted, origin, never) is None


def kept_field_read() -> Kept:
    """A kept rewrite that reads ``order.code``, checked where ``order`` was an object."""
    rewrite = rewrite_code('order.code == "1e-30"', ("order",), FILE, (), ("order",))
    assert isinstance(rewrite, Rewrite)
    found = Kept()
    found.keep(CONDITION, rewrite)
    return found


# llm-rewrite-object-fields-kept-only-where-the-input-holds-the-object
@pytest.mark.parametrize("order", [None, {"code": "0"}, [{"__class__": "m::Order"}]])
def test_an_input_where_a_field_read_s_name_is_no_object_takes_no_rewrite(order: object) -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None

    assert kept_field_read().reused(wanted, Seed.of({"order": order}), never) is None


# llm-rewrite-object-fields-kept-reused
def test_a_field_read_is_used_where_its_name_is_an_object_again() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    form = {"__class__": "m::Order", "code": "2"}
    handed: list[Mapping[str, object]] = []

    def run(code: types.CodeType, args: Mapping[str, object]) -> ExecutionResult:
        handed.append(dict(args))
        own = Branch(["==", "s", "'1e-30'"], False, Site(FILE, HELD_LINE, HELD_COL))
        return ExecutionResult(frozenset(), (own,))

    reused = kept_field_read().reused(wanted, Seed.of({"order": form}), run)

    assert reused is not None
    assert handed == [{"order": form}]


NUMBER_SITE = Site("m.py", 3, 9)
NUMBER_CONDITION = Condition(NUMBER_SITE, True)
# the number's term the kept rewrite builds s from
TERMS = {"s": ["str", "n"]}
BUILT = Built("n", TERMS, SITE)


def number_rewrite() -> NumberRewrite:
    reply = number_in("n: int\nn > 10\ns = str(n)")
    assert reply is not None
    made = number_code(reply, ("s", "o"), "<rewrite m:2:7>")
    assert isinstance(made, NumberRewrite)
    return made


def number_kept() -> Kept:
    """A kept number rewrite of the condition, whose first input was ``s = "11"`` built from
    ``n``."""
    found = Kept()
    first = Seed.of({"s": "11", "o": "x"}).numbered(BUILT, 11)
    found.keep_number(CONDITION, number_rewrite(), first)
    return found


def number_run(handed: list[Mapping[str, object]]) -> RunRewrite:
    """Runs the number's condition on the number it is handed, recording ``n > 10`` false."""

    def run(code: types.CodeType, args: Mapping[str, object]) -> ExecutionResult:
        handed.append(dict(args))
        own = Branch([">", "n", 10], False, Site(code.co_filename, HELD_LINE, HELD_COL))
        return ExecutionResult(frozenset(), (own,))

    return run


def test_a_number_rewrite_numbers_an_input_not_built_from_it() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    handed: list[Mapping[str, object]] = []
    origin = Seed.of({"s": "5", "o": "x"})

    reused = number_kept().reused(wanted, origin, number_run(handed))

    assert reused is not None
    assert reused.conditions == (CONDITION,)
    assert handed == [{"n": START}]
    assert reused.origin is not None
    assert reused.origin.built == BUILT
    assert reused.origin.values["n"] == START
    assert reused.origin.args == origin.args
    [stood] = [item for item in reused.asked if isinstance(item, Branch)]
    assert stood.expression == [">", "n", 10]
    assert stood.taken is True


def test_an_input_built_from_the_number_runs_the_condition_on_its_value() -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    handed: list[Mapping[str, object]] = []
    origin = Seed.of({"s": "40", "o": "x"}).numbered(BUILT, 40)

    reused = number_kept().reused(wanted, origin, number_run(handed))

    assert reused is not None
    assert handed == [{"n": 40}]
    assert reused.origin is not None
    assert reused.origin.values["n"] == 40


@pytest.mark.parametrize(
    "built",
    [Built("m", {"s": ["str", "m"]}, SITE), Built("n", {"s": ["int", "n"]}, SITE)],
)
def test_an_input_built_from_another_number_takes_no_number_rewrite(built: Built) -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    origin = Seed.of({"s": "5", "o": "x"}).numbered(built, 5)

    assert number_kept().reused(wanted, origin, never) is None


@pytest.mark.parametrize("s", [["5"], 5, None])
def test_an_input_whose_built_parameter_is_no_plain_value_takes_no_number_rewrite(
    s: object,
) -> None:
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None

    assert number_kept().reused(wanted, Seed.of({"s": s, "o": "x"}), never) is None


def test_a_plan_with_two_number_rewrites_takes_the_first() -> None:
    second = Branch([">", "o", 3], True, NUMBER_SITE)
    last = Branch(["<", "o", 9], True, Site("m.py", 4, 1))
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], True, SITE), second, last))
    assert wanted is not None
    found = number_kept()
    seed = Seed.of({"s": "11", "o": "x"}).numbered(BUILT, 11)
    found.keep_number(NUMBER_CONDITION, number_rewrite(), seed)
    handed: list[Mapping[str, object]] = []

    reused = found.reused(wanted, Seed.of({"s": "5", "o": "x"}), number_run(handed))

    assert reused is not None
    assert reused.conditions == (CONDITION,)
    assert handed == [{"n": START}]
    assert second in [item for item in reused.asked if isinstance(item, Branch)]


def test_a_number_rewrite_whose_input_took_the_other_side_is_dropped() -> None:
    found = number_kept()
    forks = (Branch(["==", ["float", "s"], 1e-30], False, SITE),)

    dropped = found.judged(InputRecord({"s": "5"}, forks, frozenset()), (CONDITION,))

    assert dropped == (CONDITION,)
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, SITE),))
    assert wanted is not None
    assert found.reused(wanted, Seed.of({"s": "5", "o": "x"}), number_run([])) is None
