"""A rewrite the solver shows to hold for one input only is fixed: the model is asked once more for
one that allows many, and the fixed one stands when that ask gives none."""

import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pytest

from pyct.binding.bind import Seed
from pyct.core.foundation.branch import Branch, Expression, Fact, Site
from pyct.execution.execute import ExecutionResult
from pyct.results.llm_asks import AskCost, Unanswered, Why
from pyct.results.record import InputRecord
from pyct.rewrite.ask import GivenUp, Unread
from pyct.rewrite.check import Checked
from pyct.rewrite.condition import HELD_COL, HELD_LINE, Rewrite, rewrite_code
from pyct.rewrite.kept import Kept
from pyct.rewrite.notes import RewriteRead, RewriteSkipped, RewriteTook
from pyct.rewrite.provider import RewriteReply, RewriteRequest
from pyct.rewrite.tries import Asking, Tried
from pyct.solver.answer import Answer, Error, Sat, Timeout, Unknown, Unsat
from tests.unit.rewrite.test_check import Checking, other_side, took
from tests.unit.rewrite.test_tries import ABOUT, CONDITION, FILE, FORK, GIVEN, SITE, failed

FIRST = 's == "1e-30"'
SECOND = 's == "1E-30"'
FIXED = Tried(True, True, fixed=True)
NO_ANSWER = Unanswered(Why.TIMED_OUT, "timed out", AskCost(2))
NO_FORK = GivenUp(CONDITION, None, Seed.of({"s": "0"}), None, forks=(FORK,), lines=(3,))
GUARDED = took("1e-30")
FOUND = Sat({"s": "1e-30"})


@dataclass
class Replying(Checking):
    """The run around the tries, its provider answering the n-th ask with the n-th of
    ``replies``. Its solver finds an input for each rewrite, and by default none beside it."""

    replies: Sequence[str | Unanswered] = ()
    kept: Kept = field(default_factory=Kept)
    # why each rewrite's run in turn cannot start, None when it can
    unrun: list[str | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.answers:
            self.answers = [FOUND, Unsat()] * 4

    def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
        self.reply = self.replies[self.asked]
        return super().rewrite(request)

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        unrun = self.unrun.pop(0) if self.unrun else None
        return super().run_rewrite(code, args) if unrun is None else unrun

    def tried(self, given: GivenUp = GIVEN) -> Tried:
        return Asking(self, given, ABOUT, ("s",), self.kept).tries(self)

    def keeps(self, expression: str) -> bool:
        """Whether the rewrite kept for the condition is the one ``expression`` gives."""
        made = rewrite_code(expression, ("s",), FILE)
        assert isinstance(made, Rewrite)
        return self.kept.rewrites[CONDITION].code == made.code


def test_a_fixed_answer_is_followed_by_one_ask_that_says_so() -> None:
    fake = Replying(replies=[FIRST, SECOND])

    fake.tried()

    first, second = fake.requests
    assert first.tries == ()
    [earlier] = second.tries
    assert (earlier.rewrite, earlier.fixed) == (FIRST, True)
    assert earlier.reason == "it holds for one input only"
    assert earlier.solver_gave_up is False


def test_a_second_answer_that_allows_many_inputs_is_the_one_kept() -> None:
    fake = Replying(replies=[FIRST, SECOND], answers=[FOUND, Unsat(), *[FOUND] * 4])

    assert fake.tried() == Tried(True, True)

    assert fake.asked == 2
    assert fake.keeps(SECOND)
    assert fake.notes[-1] == RewriteTook(SITE, Checked(4, False))


def test_a_second_fixed_answer_runs_its_input_and_is_the_one_kept() -> None:
    fake = Replying(replies=[FIRST, SECOND], answers=[FOUND, Unsat(), Sat({"s": "1E-30"}), Unsat()])

    assert fake.tried() == FIXED

    assert fake.asked == 2
    assert [seed.args["s"] for seed in fake.inputs] == ["1e-30", "1E-30"]
    assert fake.keeps(SECOND)


def test_a_fixed_answer_stands_when_the_next_one_fails() -> None:
    fake = Replying(
        replies=[FIRST, SECOND],
        answers=[FOUND, Unsat(), Sat({"s": "2"})],
        records=[GUARDED, other_side("2")],
    )

    assert fake.tried() == FIXED

    assert fake.asked == 2
    assert failed(fake) == ['the input {"s": "2"} took the other side']
    assert fake.keeps(FIRST)


def test_a_fixed_answer_stands_when_the_next_ask_gets_no_answer() -> None:
    fake = Replying(replies=[FIRST, NO_ANSWER])

    assert fake.tried() == Tried(True, True, unanswered=NO_ANSWER, fixed=True)

    assert fake.asked == 2
    assert fake.keeps(FIRST)


def test_a_fixed_answer_stands_when_the_model_then_says_impossible() -> None:
    fake = Replying(replies=[FIRST, "impossible"])

    assert fake.tried() == FIXED

    assert fake.asked == 2
    # nothing says it is impossible
    assert fake.notes == [RewriteRead(SITE, FIRST), RewriteTook(SITE, Checked(1, True))]
    assert fake.keeps(FIRST)


def test_a_fixed_answer_stands_when_no_rewrite_can_run_at_the_next_ask() -> None:
    fake = Replying(replies=[FIRST], blocks=[None, "cannot fork"])

    assert fake.tried() == FIXED

    assert fake.asked == 1
    assert fake.notes[-1] == RewriteSkipped(SITE, "cannot fork")


def test_a_fixed_answer_stands_when_the_next_rewrite_cannot_run() -> None:
    fake = Replying(replies=[FIRST, SECOND], unrun=[None, "cannot fork"])

    assert fake.tried() == FIXED

    assert fake.keeps(FIRST)


def test_a_fixed_answer_on_the_last_try_is_followed_by_no_ask() -> None:
    fake = Replying(replies=["no rewrite"] * 3 + [FIRST])

    assert fake.tried() == FIXED

    assert fake.asked == 4


def test_a_fixed_answer_on_the_third_try_is_followed_by_the_fourth() -> None:
    fake = Replying(replies=["no rewrite"] * 2 + [FIRST, "no rewrite"])

    assert fake.tried() == FIXED

    assert [each.fixed for each in fake.requests[3].tries] == [False, False, True]


def test_a_fixed_answer_that_spent_the_tokens_is_followed_by_no_ask() -> None:
    fake = Replying(replies=[FIRST], left=0)

    assert fake.tried() == Tried(True, True, fixed=True, spent=True)


def test_a_second_answer_that_spent_the_tokens_says_so() -> None:
    @dataclass
    class Spending(Replying):
        def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
            self.left = 1 - self.asked
            return super().rewrite(request)

    fake = Spending(replies=[FIRST, "no rewrite"])

    assert fake.tried() == Tried(True, True, fixed=True, spent=True)


def test_a_fixed_answer_that_spent_the_budget_is_followed_by_no_ask() -> None:
    # the first ask and the solver's go ahead, then the run is over
    fake = Replying(replies=[FIRST], goes=[True, True, False])

    assert fake.tried() == FIXED


def test_an_answer_that_holds_for_two_inputs_is_not_fixed() -> None:
    fake = Replying(replies=[FIRST], answers=[FOUND, Sat({"s": "1E-30"}), Unsat()])

    assert fake.tried() == Tried(True, True)

    assert fake.notes[-1] == RewriteTook(SITE, Checked(2, True))


def test_a_no_fork_answer_is_fixed_once_the_solver_finds_no_other_input() -> None:
    fake = Replying(replies=[FIRST, FIRST], record=GUARDED)

    assert fake.tried(NO_FORK) == FIXED

    # Then each answer's second ask holds its own fork and its input ruled out
    site = Site(FILE, HELD_LINE, HELD_COL)
    own = Branch(["==", "s", "'1e-30'"], True, site)
    assert fake.asks == [(own,), (own, Branch(own.expression, False, site))] * 2
    assert fake.notes[1] == RewriteTook(SITE, Checked(1, True))
    assert fake.requests[1].tries[0].fixed is True


@pytest.mark.parametrize(
    "answer", [Timeout(), Unknown(), Error("cvc5 said no"), None, Sat({"s": "1E-30"})]
)
def test_a_no_fork_answer_not_shown_to_be_fixed_is_kept_with_no_other_ask(
    answer: Answer | None,
) -> None:
    fake = Replying(replies=[FIRST], answers=[FOUND, answer], record=GUARDED)

    assert fake.tried(NO_FORK) == Tried(True, True)

    assert len(fake.asks) == 2
    # the other input the solver found does not run
    assert [seed.args["s"] for seed in fake.inputs] == ["1e-30"]
    assert fake.notes[-1] == RewriteTook(SITE, None)
    assert fake.keeps(FIRST)


OWN: Expression = ["==", "s", "'a'"]


@dataclass
class Recording(Replying):
    """The run around the tries, each rewrite recording ``before`` and then its own fork on
    ``own``, at sites of its own code."""

    before: tuple[tuple[Expression, bool], ...] = ()
    own: Expression = field(default_factory=lambda: OWN)
    fact: Expression = None

    def run_rewrite(self, code: types.CodeType, args: Mapping[str, object]) -> ExecutionResult:
        earlier = Site(code.co_filename, HELD_LINE, HELD_COL + 1)
        forks = [Branch(each, True, earlier, raising) for each, raising in self.before]
        own = Branch(self.own, False, Site(code.co_filename, HELD_LINE, HELD_COL))
        facts = () if self.fact is None else (Fact(self.fact, True, earlier),)
        return ExecutionResult(frozenset(), (*forks, own), facts=facts)


# a list's length, which the solver can meet with other items than an input's
LENGTH: Expression = ["==", ["len", "xs"], 3]
NOT_SHOWN = {
    "a side of the rewrite's own that another input may leave": Recording(
        before=((["<", "s", "'b'"], False),)
    ),
    "a fact another input may not meet": Recording(fact=["==", ["len", "s"], 1]),
    "a list read whole": Recording(own=["&", LENGTH, OWN]),
}


@pytest.mark.parametrize("no_fork", [False, True], ids=["fork", "no fork"])
@pytest.mark.parametrize("why", NOT_SHOWN)
def test_unsat_that_does_not_cover_every_input_shows_no_fixed_answer(
    why: str, no_fork: bool
) -> None:
    shape = NOT_SHOWN[why]
    fake = Recording(replies=[FIRST], before=shape.before, own=shape.own, fact=shape.fact)
    fake.record = InputRecord({}, (Branch(FORK.expression, True, SITE),), frozenset({3}))
    origin = Seed.of({"s": "0", "xs": [1, 2, 3]})
    given = GivenUp(CONDITION, None if no_fork else GIVEN.plan, origin, None, (FORK,), (3,))

    tried = Asking(fake, given, ABOUT, ("s", "xs"), fake.kept).tries(fake)

    assert tried == Tried(True, True)
    assert fake.notes[-1] == RewriteTook(SITE, None if no_fork else Checked(1, False))
    # a condition with no fork is not asked about for nothing
    assert len(fake.asks) == (1 if no_fork else 2)


def test_a_fork_before_a_raise_leaves_a_fixed_answer_fixed() -> None:
    # any input on its other side makes the rewrite raise, so the rewrite does not hold for it
    fake = Recording(replies=[FIRST, FIRST], before=(([">", ["len", "s"], 0], True),))

    assert fake.tried() == FIXED
