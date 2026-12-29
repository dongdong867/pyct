"""A rewrite of a condition with a fork is kept only after its check: the solver's further inputs
for it each take the wanted side, or the solver finds none; any other end fails the try or ends
the tries, and keeps nothing."""

import types
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest

from pyct.binding.bind import Seed
from pyct.branches.plan import Plan
from pyct.core.foundation.branch import Branch, Fact, Site
from pyct.execution.execute import ExecutionResult
from pyct.results.record import InputRecord, MissWhy, Stop, StopKind
from pyct.rewrite.ask import GivenUp, Unread
from pyct.rewrite.condition import HELD_COL, HELD_LINE
from pyct.rewrite.kept import Kept
from pyct.rewrite.notes import RewriteTook
from pyct.rewrite.tries import Asking, Tried
from pyct.solver.answer import Answer, Error, Sat, Timeout, Unknown, Unsat
from tests.unit.rewrite.test_tries import (
    ABOUT,
    CONDITION,
    FILE,
    FORK,
    GIVEN,
    PLAN,
    SITE,
    Fake,
    failed,
)


def took(s: str) -> InputRecord:
    return InputRecord({"s": s}, (Branch(FORK.expression, True, SITE),), frozenset({3}))


def other_side(s: str) -> InputRecord:
    return InputRecord({"s": s}, (Branch(FORK.expression, False, SITE),), frozenset({4}))


@dataclass
class Checking(Fake):
    """The run around the tries, answering each solver ask and running each input in turn from
    ``answers`` and ``records``, then as ``Fake`` does; it keeps each input it ran, and goes on
    for each try's checks."""

    goes: list[bool] = field(default_factory=lambda: [True] * 100)
    answers: list[Answer | None] = field(default_factory=list)
    records: list[InputRecord | Stop] = field(default_factory=list)
    inputs: list[Seed] = field(default_factory=list)

    def ask(self, asked: tuple[Branch | Fact, ...], given: GivenUp) -> Answer | None:
        self.asks.append(asked)
        return self.answers.pop(0) if self.answers else self.answer

    def run_input(self, seed: Seed, plan: Plan | None) -> InputRecord | Stop:
        self.inputs.append(seed)
        return self.records.pop(0) if self.records else self.record


def asking(fake: Fake, kept: Kept) -> Asking:
    return Asking(fake, GIVEN, ABOUT, ("s",), kept)


def checked_once(second: Answer | None, record: InputRecord | Stop | None = None) -> Checking:
    """A run whose every try's first input takes the wanted side, and whose check's first ask
    answers ``second``, its input giving ``record``."""
    records: list[InputRecord | Stop] = [took("1e-30")]
    if record is not None:
        records.append(record)
    return Checking(answers=[Sat({"s": "1e-30"}), second] * 4, records=records * 4)


# llm-rewrite-kept
def test_a_check_input_on_the_other_side_fails_the_try_with_it() -> None:
    # Given a check whose first further input meets the rewrite yet takes the other side
    fake = checked_once(Sat({"s": "1E-30"}), other_side("1E-30"))

    # When the tries run
    asking(fake, Kept()).tries(fake)

    # Then try 1 fails, naming that input
    assert failed(fake)[0] == 'the input {"s": "1E-30"} meets it, yet took the other side'


# llm-rewrite-kept
def test_the_next_ask_carries_the_check_input_on_the_other_side() -> None:
    # Given a check whose first further input takes the other side
    fake = checked_once(Sat({"s": "1E-30"}), other_side("1E-30"))

    # When the tries run
    asking(fake, Kept()).tries(fake)

    # Then the second ask carries try 1 with that input
    [earlier] = fake.requests[1].tries
    assert earlier.rewrite == 's == "1e-30"'
    assert earlier.reason == 'the input {"s": "1E-30"} meets it, yet took the other side'


# llm-rewrite-kept
def test_a_check_input_runs_also_when_the_rewrite_is_not_kept() -> None:
    # Given checks whose further input takes the other side at every try
    fake = checked_once(Sat({"s": "1E-30"}), other_side("1E-30"))
    kept = Kept()

    # When the tries run
    found = asking(fake, kept).tries(fake)

    # Then nothing is kept, and each check input ran on the real code
    assert found == Tried(False, True, all_failed=True)
    assert CONDITION not in kept.rewrites
    assert [seed.args["s"] for seed in fake.inputs] == ["1e-30", "1E-30"] * 4


# llm-rewrite-kept
def test_unsat_for_another_input_keeps_the_rewrite() -> None:
    from pyct.rewrite.check import Checked

    # Given a check whose first further ask is unsat
    fake = checked_once(Unsat())
    kept = Kept()

    # When the tries run
    found = asking(fake, kept).tries(fake)

    # Then the rewrite is kept after its one input, the only one it holds for
    assert found == Tried(True, True)
    assert CONDITION in kept.rewrites
    assert fake.notes[-1] == RewriteTook(SITE, Checked(1, True))


# llm-rewrite-kept
@pytest.mark.parametrize("answer", [Timeout(), Unknown()])
def test_a_timeout_for_another_input_keeps_nothing(answer: Answer) -> None:
    # Given checks whose further ask the solver gives up on at every try
    fake = checked_once(answer)
    kept = Kept()

    # When the tries run
    found = asking(fake, kept).tries(fake)

    # Then nothing is kept
    assert found == Tried(False, True, all_failed=True)
    assert CONDITION not in kept.rewrites


# llm-rewrite-check-said
@pytest.mark.parametrize(("answer", "said"), [(Timeout(), "timeout"), (Unknown(), "unknown")])
def test_a_check_the_solver_cannot_answer_fails_the_try(answer: Answer, said: str) -> None:
    # Given a check whose further ask the solver gives up on
    fake = checked_once(answer)

    # When the tries run
    asking(fake, Kept()).tries(fake)

    # Then try 1 fails with the solver's answer for another input
    assert failed(fake)[0] == f"the solver answered {said} for another input"


# llm-rewrite-kept
def test_a_budget_spent_in_the_check_keeps_nothing() -> None:
    # Given a check with no time left for its ask
    fake = checked_once(None)
    kept = Kept()

    # When the tries run
    ended = asking(fake, kept).tries(fake)

    # Then the tries end, and nothing is kept
    assert ended == Tried(False, True, ended="budget spent")
    assert CONDITION not in kept.rewrites


def test_the_check_runs_past_the_full_coverage_stop() -> None:
    from pyct.rewrite.check import Checked

    # Given a run that stops going once the try's first input covers every line
    fake = Checking(goes=[True, True, False, False, False, False], answer=Sat({"s": "1e-30"}))
    kept = Kept()

    # When the tries run
    found = asking(fake, kept).tries(fake)

    # Then the check still asks for and runs its 3 further inputs, and keeps the rewrite
    assert found == Tried(True, True)
    assert len(fake.inputs) == 4
    assert fake.notes[-1] == RewriteTook(SITE, Checked(4, False))
    assert CONDITION in kept.rewrites


@dataclass
class ReadsAnItem(Checking):
    """The run around the tries, running each rewrite as recording its own fork on the item
    ``xs[0]``, on the other side."""

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        site = Site(code.co_filename, HELD_LINE, HELD_COL)
        return ExecutionResult(frozenset(), (Branch(["==", ["[]", "xs", 0], 5], False, site),))


def test_a_check_on_an_item_rules_out_each_earlier_value() -> None:
    # Given a rewrite on the item xs[0] of a tracked list, which is no leaf of the input
    given = GivenUp(CONDITION, PLAN, Seed.of({"xs": [7, 1]}), MissWhy.TIMEOUT)
    fake = ReadsAnItem(reply="xs[0] == 5", answer=Sat({}))

    # When its check asks for further inputs, each the same as the first
    Asking(fake, given, ABOUT, ("xs",), Kept()).tries(fake)

    # Then each check ask rules out each earlier input on that item's value
    ruled = Branch(["==", ["[]", "xs", 0], 7], False, Site(FILE, HELD_LINE, HELD_COL))
    assert fake.asks[1][-1:] == (ruled,)
    assert fake.asks[2][-2:] == (ruled, ruled)


@dataclass
class ReadsALength(Checking):
    """The run around the tries, running each rewrite as recording its own fork on the length of
    the list ``xs``, which is no leaf of the input."""

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        site = Site(code.co_filename, HELD_LINE, HELD_COL)
        return ExecutionResult(frozenset(), (Branch(["==", ["len", "xs"], 3], False, site),))


# llm-rewrite-kept
def test_a_check_with_no_value_to_rule_out_asks_for_no_further_input() -> None:
    # Given a rewrite whose own fork reads the length of a list, no value the input holds as a leaf
    given = GivenUp(CONDITION, PLAN, Seed.of({"xs": [7, 1]}), MissWhy.TIMEOUT)
    fake = ReadsALength(reply="len(xs) == 3", answer=Sat({}))
    kept = Kept()

    # When the tries run
    found = Asking(fake, given, ABOUT, ("xs",), kept).tries(fake)

    # Then the one ask the try makes is the only one, and the rewrite is kept with no check count
    assert found == Tried(True, True)
    assert len(fake.asks) == 1
    assert len(fake.inputs) == 1
    assert fake.notes[-1] == RewriteTook(SITE, None)


def test_a_check_input_that_meets_the_stop_ends_the_tries() -> None:
    # Given a check whose further input meets the run's stop
    fake = checked_once(Sat({"s": "1E-30"}), Stop(StopKind.BUDGET))
    kept = Kept()

    # When the tries run
    found = asking(fake, kept).tries(fake)

    # Then the tries end, and nothing is kept
    assert found == Tried(False, True, ended="budget spent")
    assert CONDITION not in kept.rewrites


def test_a_solver_failure_in_the_check_fails_the_try() -> None:
    # Given a check whose further ask the solver fails on
    fake = checked_once(Error("cvc5 said no"))

    # When the tries run
    asking(fake, Kept()).tries(fake)

    # Then try 1 fails with what the solver said
    assert failed(fake)[0] == "the solver failed: cvc5 said no"


def test_a_condition_with_no_fork_is_kept_with_no_check() -> None:
    # Given a condition that recorded no fork, and an input that runs a line its side guards
    given = GivenUp(CONDITION, None, Seed.of({"s": "0"}), None, forks=(FORK,), lines=(3,))
    fake = Checking(records=[took("1e-30")])

    # When the tries run
    found = Asking(fake, given, ABOUT, ("s",), Kept()).tries(fake)

    # Then the rewrite is kept after the one ask, with no check
    assert found == Tried(True, True)
    assert len(fake.asks) == 1
    assert fake.notes[-1] == RewriteTook(SITE, None)
