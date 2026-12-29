"""A number-form try runs the reply's condition on its number, builds each parameter the reply
names from the solver's answer in a child, and fails, with its reason, on a build that gives no
plain value, raises, branches on the number or keeps no term on it; a build that cannot run ends
the tries."""

import json
import types
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest

from pyct.binding.bind import Seed
from pyct.branches.plan import plan
from pyct.core.foundation.branch import Branch, Fact, Site
from pyct.execution.execute import ExecutionResult
from pyct.results.causes import Condition
from pyct.results.failure import Failure, FailureKind
from pyct.results.llm_asks import AskCost, Unanswered
from pyct.results.record import DowngradeCount, InputRecord, MissWhy, Stop
from pyct.rewrite.ask import GivenUp, Unread
from pyct.rewrite.condition import HELD_COL, HELD_LINE
from pyct.rewrite.kept import Kept
from pyct.rewrite.notes import RewriteFailed, RewriteNote, RewriteSkipped
from pyct.rewrite.number import NumberRewrite, number_code, number_in
from pyct.rewrite.number_try import BuildRun, NumberTry
from pyct.rewrite.outcomes import TryFailed
from pyct.rewrite.provider import RewriteReply, RewriteRequest
from pyct.rewrite.request import About
from pyct.rewrite.tries import ASKS, Asking, Tried
from pyct.solver.answer import Answer, Sat

SITE = Site("m.py", 2, 7)
FORK = Branch(["==", ["float", "s"], 1e-30], False, SITE)
PLAN = plan((FORK,))
assert PLAN is not None
GIVEN = GivenUp(Condition(SITE, True), PLAN, Seed.of({"s": "5", "t": "keep"}), MissWhy.TIMEOUT)
# the same condition when it recorded no fork, its side guarding line 3, which each input runs
NO_FORK = GivenUp(GIVEN.condition, None, GIVEN.origin, None, lines=(3,))
ABOUT = About("f", "m:2:7", "f", "def f(s, t):\n    ...", {"m.py": "m"})
FILE = "<rewrite m:2:7>"
TEXT = "n: int\nn > 10\ns = str(n)"
# a build whose value pyct follows nothing of the number into
NO_TERM = BuildRun(json.dumps({"s": "31"}), {}, ExecutionResult(frozenset(), ()))
FOLLOWS_NOTHING = "pyct follows no value from n into the input"


def coded(text: str = TEXT) -> NumberRewrite:
    reply = number_in(text)
    assert reply is not None
    made = number_code(reply, ("s", "t"), FILE, (), ())
    assert isinstance(made, NumberRewrite)
    return made


def built(values: Mapping[str, object], result: ExecutionResult | None = None) -> BuildRun:
    return BuildRun(
        json.dumps(values),
        {name: ["str", "n"] for name in values},
        result or ExecutionResult(frozenset(), ()),
    )


@dataclass
class Fake:
    """A provider answering ``reply`` and the run around the tries."""

    reply: str = TEXT
    # None builds each parameter as the number's text, with its term
    build_run: BuildRun | str | None = None
    # the fork the condition's run records: taken on the other side, or at the number's start
    met: bool = False
    seeds: list[Seed] = field(default_factory=list)
    asks: list[tuple[object, ...]] = field(default_factory=list)
    notes: list[RewriteNote] = field(default_factory=list)
    built_on: list[Mapping[str, object]] = field(default_factory=list)

    def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
        return RewriteReply(self.reply, AskCost(1))

    def going(self) -> bool:
        return True

    def blocked(self) -> str | None:
        return None

    def pause(self, seconds: float) -> None:
        pass

    def note(self, note: RewriteNote) -> None:
        self.notes.append(note)

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        fork = Branch([">", "n", 10], self.met, Site(code.co_filename, HELD_LINE, HELD_COL))
        return ExecutionResult(frozenset(), (fork,))

    def build(self, code: types.CodeType, args: Mapping[str, object]) -> BuildRun | str:
        self.built_on.append(dict(args))
        if self.build_run is not None:
            return self.build_run
        return built({"s": str(args["n"])})

    def ask(self, asked: tuple[Branch | Fact, ...], given: GivenUp) -> Answer | None:
        self.asks.append(asked)
        # a new number each time, since each ask of a check rules out the earlier ones
        return Sat({"n": 10 + len(self.asks)})

    def run_input(self, seed: Seed, plan: object) -> InputRecord | Stop:
        self.seeds.append(seed)
        return InputRecord(dict(seed.args), (Branch(FORK.expression, True, SITE),), frozenset({3}))


def tried(fake: Fake, given: GivenUp = GIVEN) -> Tried:
    return Asking(fake, given, ABOUT, ("s", "t"), Kept()).tries(fake)


def test_a_parameter_with_no_build_keeps_the_given_up_value() -> None:
    fake = Fake()

    seed = NumberTry(coded(), GIVEN, fake)({"n": 31})

    assert isinstance(seed, Seed)
    assert seed.args == {"s": "31", "t": "keep"}
    assert seed.values["n"] == 31
    assert seed.terms == {"s": ["str", "n"]}
    assert fake.built_on == [{"n": 31}]


def test_a_build_that_gives_a_list_fails_the_try() -> None:
    fake = Fake(build_run=built({"s": [1, 2]}))

    made = NumberTry(coded(), GIVEN, fake)({"n": 31})

    assert made == TryFailed("the build of s gives a list")
    assert fake.seeds == []


def test_a_build_that_raises_fails_the_try() -> None:
    raised = Failure(FailureKind.TARGET_RAISED, "ZeroDivisionError: division by zero")
    fake = Fake(build_run=BuildRun(None, {}, ExecutionResult(frozenset(), (), failure=raised)))

    made = NumberTry(coded(), GIVEN, fake)({"n": 7})

    assert made == TryFailed("the build raised on n = 7: ZeroDivisionError: division by zero")
    assert fake.seeds == []


def test_a_build_that_branches_on_the_number_fails_the_try() -> None:
    rewrite = coded()
    line = rewrite.lines["s"].start
    fork = Branch(["<", "n", 0], True, Site(rewrite.build.co_filename, line, 0))
    fake = Fake(build_run=built({"s": "31"}, ExecutionResult(frozenset(), (fork,))))

    made = NumberTry(rewrite, GIVEN, fake)({"n": 31})

    assert made == TryFailed("the build of s branches on n")
    assert fake.seeds == []


def test_a_build_with_no_term_on_the_number_runs_its_input_and_fails_the_try() -> None:
    fake = Fake(build_run=NO_TERM)

    made = NumberTry(coded(), GIVEN, fake)({"n": 31})

    assert made == TryFailed(FOLLOWS_NOTHING)
    assert [seed.args for seed in fake.seeds] == [{"s": "31", "t": "keep"}]


def test_a_term_on_one_built_parameter_is_enough() -> None:
    values = json.dumps({"s": "31", "t": "fixed"})
    one_term = BuildRun(values, {"s": ["str", "n"]}, ExecutionResult(frozenset(), ()))
    rewrite = coded("n: int\nn > 10\ns = str(n)\nt = [n, 'fixed'][1]")

    seed = NumberTry(rewrite, GIVEN, Fake(build_run=one_term))({"n": 31})

    assert isinstance(seed, Seed)
    assert seed.args == {"s": "31", "t": "fixed"}
    assert seed.terms == {"s": ["str", "n"]}


@pytest.mark.parametrize("given", [GIVEN, NO_FORK], ids=["fork", "no fork"])
def test_a_build_with_no_term_fails_each_try_on_its_first_solver_ask(given: GivenUp) -> None:
    fake = Fake(build_run=NO_TERM)

    assert tried(fake, given) == Tried(False, True, all_failed=True)

    failed = [note for note in fake.notes if isinstance(note, RewriteFailed)]
    assert [note.reason for note in failed] == [FOLLOWS_NOTHING] * ASKS
    assert len(fake.asks) == ASKS


def test_a_number_condition_met_at_its_start_still_asks_the_solver() -> None:
    fake = Fake(met=True)

    assert tried(fake) == Tried(True, True)
    assert len(fake.asks) >= 1


def test_a_build_that_cannot_fork_ends_the_tries() -> None:
    fake = Fake(build_run="cannot fork")

    assert tried(fake) == Tried(False, True, ended="cannot fork")
    assert fake.notes[-1] == RewriteSkipped(SITE, "cannot fork")
    assert fake.seeds == []


def test_a_note_in_the_build_s_own_code_does_not_fail_the_try() -> None:
    rewrite = coded()
    site = Site(rewrite.build.co_filename, rewrite.lines["s"].start, 0)
    note = DowngradeCount("[].append", 1, site, not_plain=True)
    result = ExecutionResult(frozenset(), (), downgrades=(note,))
    fake = Fake(build_run=built({"s": "31"}, result))

    made = NumberTry(rewrite, GIVEN, fake)({"n": 31})

    assert isinstance(made, Seed)
