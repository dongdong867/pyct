"""The check of a number-form rewrite counts the distinct inputs built from the number: one that
repeats does not run, and the solver is asked once for a number that builds another, whose ``unsat``
fails the try when only one input was ever built."""

import json
import math
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import pytest

from pyct.binding.bind import Seed
from pyct.core.foundation.branch import Branch, Expression, Fact, Site
from pyct.execution.execute import ExecutionResult
from pyct.results.record import InputRecord, MissWhy
from pyct.rewrite.ask import GivenUp
from pyct.rewrite.check import Checked
from pyct.rewrite.condition import HELD_COL, HELD_LINE
from pyct.rewrite.kept import Kept
from pyct.rewrite.notes import RewriteTook
from pyct.rewrite.number_try import BuildRun
from pyct.rewrite.tries import ASKS, Asking, Tried
from pyct.solver.answer import Answer, Error, Sat, Timeout, Unknown, Unsat
from pyct.solver.cvc5 import solve
from tests.unit.rewrite.test_tries import ABOUT, CONDITION, FORK, PLAN, SITE, Fake, failed

GIVEN = GivenUp(CONDITION, PLAN, Seed.of({"s": "5", "t": "keep"}), MissWhy.TIMEOUT)
SAME_INPUT = "every number builds the same input"
NOT_SHOWN = "pyct finds no number that builds another input"
# the terms of builds that several tests share
CONSTANT: Expression = ["str", ["*", "n", 0]]
HUNDREDS: Expression = ["str", ["//", "n", 100]]


@dataclass
class Numbered(Fake):
    """The run around the tries of a number form ``condition`` with ``builds``, each parameter's
    value and term for a number. The solver answers from ``numbers`` in turn, a number or an
    answer as it is, or, with none given, for real. Each input takes the wanted side."""

    condition: tuple[str, Expression] = ("n > 0", [">", "n", 0])
    builds: Mapping[str, Callable[[int], tuple[object, Expression]]] = field(default_factory=dict)
    numbers: list[int | Answer] = field(default_factory=list)
    goes: list[bool] = field(default_factory=lambda: [True] * 100)
    built_on: list[int] = field(default_factory=list)
    inputs: list[Seed] = field(default_factory=list)
    kept: Kept = field(default_factory=Kept)

    def __post_init__(self) -> None:
        lines = [f"{param} = str(n)" for param in self.builds]
        self.reply = "\n".join(["n: int", self.condition[0], *lines])
        self.scripted = bool(self.numbers)

    def run_rewrite(self, code: types.CodeType, args: Mapping[str, object]) -> ExecutionResult:
        fork = Branch(self.condition[1], True, Site(code.co_filename, HELD_LINE, HELD_COL))
        return ExecutionResult(frozenset(), (fork,))

    def build(self, code: types.CodeType, args: Mapping[str, object]) -> BuildRun:
        number = args["n"]
        assert isinstance(number, int)
        self.built_on.append(number)
        made = {param: build(number) for param, build in self.builds.items()}
        values = json.dumps({param: value for param, (value, _) in made.items()})
        terms = {param: term for param, (_, term) in made.items() if term is not None}
        return BuildRun(values, terms, ExecutionResult(frozenset(), ()))

    def ask(self, asked: tuple[Branch | Fact, ...], given: GivenUp) -> Answer | None:
        self.asks.append(asked)
        if not self.scripted:
            return solve(asked, {"n": int}, 60.0)
        # past the script the tries go on with no check to read
        answer = self.numbers.pop(0) if self.numbers else Error("no more answers")
        return Sat({"n": answer}) if isinstance(answer, int) else answer

    def run_input(self, seed: Seed, plan: object) -> InputRecord:
        self.inputs.append(seed)
        return InputRecord(dict(seed.args), (Branch(FORK.expression, True, SITE),), frozenset())

    def tried(self) -> Tried:
        return Asking(self, GIVEN, ABOUT, ("s", "t"), self.kept).tries(self)

    def values(self, param: str = "s") -> list[object]:
        """The value of ``param`` on each input that ran, in turn."""
        return [seed.args[param] for seed in self.inputs]


def hundreds(n: int) -> tuple[object, Expression]:
    return str(n // 100), HUNDREDS


def constant(n: int) -> tuple[object, Expression]:
    return str(n * 0), CONSTANT


def digits(n: int) -> tuple[object, Expression]:
    return f"{n}@x", ["+", ["str", "n"], "'@x'"]


def test_an_input_that_changes_later_is_found_by_one_ask_and_only_new_inputs_count() -> None:
    fake = Numbered(builds={"s": hundreds})

    assert fake.tried() == Tried(True, True)

    # the first repeat leads straight to a number that builds another input
    repeat = next(at for at, n in enumerate(fake.built_on) if at and n < 100)
    assert fake.built_on[repeat + 1] >= 100
    # each repeat costs one ask more, and does not run
    assert len(set(fake.values())) == len(fake.inputs) == 4
    assert len(fake.asks) == len(fake.built_on)
    assert fake.notes[-1] == RewriteTook(SITE, Checked(4, False))


def test_a_build_of_two_inputs_is_kept_as_the_only_ones() -> None:
    fake = Numbered(builds={"s": lambda n: (str(n % 2), ["str", ["%", "n", 2]])})

    assert fake.tried() == Tried(True, True)

    assert sorted(str(value) for value in fake.values()) == ["0", "1"]
    assert fake.notes[-1] == RewriteTook(SITE, Checked(2, True))


def test_a_build_of_one_input_fails_each_try_and_keeps_nothing() -> None:
    fake = Numbered(builds={"s": constant})

    assert fake.tried() == Tried(False, True, all_failed=True)

    assert failed(fake) == [SAME_INPUT] * ASKS
    assert fake.values() == ["0"] * ASKS
    assert fake.kept.numbers == {}


def test_a_number_ruled_out_by_the_condition_alone_keeps_the_one_input() -> None:
    fake = Numbered(condition=("n == 1", ["==", "n", 1]), builds={"s": digits})

    assert fake.tried() == Tried(True, True, fixed=True)

    # the one input of each of the two answers, the second asked for as the first is fixed
    assert fake.values() == ["1@x"] * 2
    assert fake.notes[-1] == RewriteTook(SITE, Checked(1, True))


@pytest.mark.parametrize(
    ("answer", "said", "gave_up"),
    [
        (Timeout(), "the solver answered timeout for a number that builds another input", True),
        (Unknown(), "the solver answered unknown for a number that builds another input", True),
        (Error("cvc5 said no"), "the solver failed: cvc5 said no", False),
    ],
)
def test_no_answer_for_another_input_fails_the_try(
    answer: Answer, said: str, gave_up: bool
) -> None:
    # Given a second number that builds the first input again, and no answer for another input
    fake = Numbered(builds={"s": constant}, numbers=[1, 2, answer])

    fake.tried()

    assert failed(fake)[0] == said
    assert fake.requests[1].tries[0].solver_gave_up is gave_up
    assert len(fake.requests) == ASKS
    assert fake.kept.numbers == {}


def test_inputs_that_all_differ_never_lead_to_the_ask_for_another() -> None:
    first = 10**64 + 1
    fake = Numbered(
        condition=("n > 10**64", [">", "n", 10**64]),
        builds={"s": digits},
        numbers=[first, first + 1, first + 2, first + 3],
    )

    assert fake.tried() == Tried(True, True)

    # Then the four asks hold the condition and each earlier number ruled out, nothing else
    [own] = fake.asks[0]
    assert isinstance(own, Branch)
    out = tuple(Branch(["==", "n", first + at], False, own.site) for at in range(3))
    assert fake.asks == [(own, *out[:at]) for at in range(4)]
    assert fake.notes[-1] == RewriteTook(SITE, Checked(4, False))


def test_a_check_makes_two_asks_at_most_for_each_further_input() -> None:
    # Given a repeat before each further input
    fake = Numbered(builds={"s": hundreds}, numbers=[1, 2, 100, 3, 200, 4, 300])

    assert fake.tried() == Tried(True, True)

    assert fake.values() == ["0", "1", "2", "3"]
    assert len(fake.asks) == 7
    assert fake.notes[-1] == RewriteTook(SITE, Checked(4, False))


def test_an_input_changes_when_any_one_built_parameter_does() -> None:
    fake = Numbered(builds={"s": constant, "t": hundreds})

    assert fake.tried() == Tried(True, True)

    assert set(fake.values("s")) == {"0"}
    assert len(set(fake.values("t"))) == len(fake.inputs) == 4


def test_equal_values_of_other_types_are_other_inputs() -> None:
    values = {1: 1, 2: 1.0, 3: True, 4: 0}
    fake = Numbered(builds={"s": lambda n: (values[n], "n")}, numbers=[1, 2, 3, 4])

    assert fake.tried() == Tried(True, True)

    assert [(type(value), value) for value in fake.values()] == [
        (int, 1),
        (float, 1.0),
        (bool, True),
        (int, 0),
    ]


def test_zeros_of_the_two_signs_are_two_inputs() -> None:
    # Given a build of 0.0 for a number above zero and of -0.0 for one below, which are equal
    fake = Numbered(
        condition=("n != 0", ["!=", "n", 0]),
        builds={"s": lambda n: (math.copysign(0.0, n), ["copysign", 0.0, "n"])},
    )

    assert fake.tried() == Tried(True, True)

    assert sorted(str(value) for value in fake.values()) == ["-0.0", "0.0"]
    assert fake.notes[-1] == RewriteTook(SITE, Checked(2, True))


def test_a_nan_is_the_same_input_as_a_nan() -> None:
    nan = math.nan
    fake = Numbered(builds={"s": lambda n: (n * nan, ["*", ["float", "n"], nan])})

    assert fake.tried() == Tried(False, True, all_failed=True)

    assert failed(fake) == [SAME_INPUT] * ASKS


def test_a_parameter_with_no_term_leaves_the_one_input_not_shown() -> None:
    # Given a parameter pyct follows nothing of the number into, which could change unseen
    fake = Numbered(
        builds={"s": constant, "t": lambda n: ("abc"[:n], None)}, numbers=[3, 4, Unsat()]
    )

    fake.tried()

    assert failed(fake)[0] == NOT_SHOWN


def test_two_inputs_not_shown_to_be_the_only_ones_are_not_said_to_be() -> None:
    # Given one unfollowed parameter that builds two inputs, then repeats
    builds = {"s": constant, "t": lambda n: ("ab"[:n], None)}
    fake = Numbered(builds=builds, numbers=[1, 2, 3, Unsat()])

    assert fake.tried() == Tried(True, True)

    assert fake.values("t") == ["a", "ab"]
    assert fake.notes[-1] == RewriteTook(SITE, Checked(2, False))


def test_two_inputs_on_one_side_of_an_own_fork_are_not_said_to_be_the_only_ones() -> None:
    @dataclass
    class Sided(Numbered):
        """The condition's run records a fork of its own before its last one."""

        def run_rewrite(self, code: types.CodeType, args: Mapping[str, object]) -> ExecutionResult:
            [own] = super().run_rewrite(code, args).branches
            before = Branch(["<", "n", 9], True, Site(code.co_filename, HELD_LINE, HELD_COL + 1))
            return ExecutionResult(frozenset(), (before, own))

    fake = Sided(
        builds={"s": lambda n: (str(n % 2), ["str", ["%", "n", 2]])}, numbers=[1, 2, 3, Unsat()]
    )

    assert fake.tried() == Tried(True, True)

    assert fake.notes[-1] == RewriteTook(SITE, Checked(2, False))


def test_a_term_that_differs_between_numbers_shows_nothing_and_is_not_asked() -> None:
    # Given a term that holds a value pyct lost, so each number has a term of its own
    def cut(n: int) -> tuple[object, Expression]:
        return "0", ["[:]", ["str", ["*", "n", 0]], None, n]

    fake = Numbered(builds={"s": cut}, numbers=[1, 2])

    fake.tried()

    assert failed(fake)[0] == NOT_SHOWN
    # the first try's two asks, then one for each later try
    assert len(fake.asks) == 2 + ASKS - 1


def test_a_repeat_from_the_ask_for_another_input_fails_the_try() -> None:
    # Given a build whose real value does not follow its term, which holds 100 for another input
    fake = Numbered(builds={"s": lambda n: ("0", HUNDREDS)}, numbers=[1, 2, 100])

    fake.tried()

    assert failed(fake)[0] == "the solver's n = 100 for another input builds an earlier one again"
    assert fake.values()[:1] == ["0"]
    assert len(fake.asks) == 3 + ASKS - 1
