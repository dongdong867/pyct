"""One condition's tries end early on an ask with no answer, a rewrite that cannot run, a spent
budget or an input that met the run's stop, and fail with a reason for each other miss."""

import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pytest

from pyct.binding.bind import Seed
from pyct.binding.built import Built
from pyct.branches.plan import Plan, plan
from pyct.core.foundation.branch import Branch, Fact, Site
from pyct.execution.execute import ExecutionResult
from pyct.results.causes import Condition
from pyct.results.failure import Failure, FailureKind
from pyct.results.llm_asks import AskCost, Unanswered, Why
from pyct.results.record import InputRecord, MissWhy, Stop, StopKind
from pyct.rewrite import tries
from pyct.rewrite.ask import GivenUp, Unread
from pyct.rewrite.condition import HELD_COL, HELD_LINE, Rewrite, rewrite_code
from pyct.rewrite.kept import Kept
from pyct.rewrite.kinds import Kinds
from pyct.rewrite.notes import (
    RewriteFailed,
    RewriteImpossible,
    RewriteNote,
    RewriteRead,
    RewriteSkipped,
)
from pyct.rewrite.provider import RewriteReply, RewriteRequest
from pyct.rewrite.request import VALUE_SIZE, About
from pyct.rewrite.tries import Asking, Tried
from pyct.solver.answer import Answer, Error, Sat

SITE = Site("m.py", 2, 7)
CONDITION = Condition(SITE, True)
FORK = Branch(["==", ["float", "s"], 1e-30], False, SITE)
PLAN = plan((FORK,))
assert PLAN is not None
GIVEN = GivenUp(CONDITION, PLAN, Seed.of({"s": "0"}), MissWhy.TIMEOUT)
ABOUT = About("f", "m:2:7", "f", "def f(s):\n    ...", {"m.py": "m"})
FILE = "<rewrite m:2:7>"


def own(taken: bool) -> Branch:
    return Branch(["==", "s", "'1e-30'"], taken, Site(FILE, HELD_LINE, HELD_COL))


@dataclass
class Fake:
    """A provider answering ``reply`` and the run around the tries, each part as given."""

    reply: str | Unanswered = 's == "1e-30"'
    # None runs each rewrite as recording its own fork, in its own file, on the other side
    ran: ExecutionResult | Unread | str | None = None
    record: InputRecord | Stop = field(
        default_factory=lambda: InputRecord(
            {"s": "1e-30"}, (Branch(FORK.expression, True, SITE),), frozenset()
        )
    )
    goes: list[bool] = field(default_factory=lambda: [True] * 10)
    # why no rewrite can run at each ask, None when one can
    blocks: list[str | None] = field(default_factory=lambda: list[str | None]([None] * 10))
    answer: Answer | None = field(default_factory=lambda: Sat({"s": "1e-30"}))
    asks: list[tuple[object, ...]] = field(default_factory=list)
    notes: list[RewriteNote] = field(default_factory=list)
    asked: int = 0
    # the tokens each reply leaves under the limit, None when unknown
    left: int | None = None
    requests: list[RewriteRequest] = field(default_factory=list)
    # the arguments each rewrite's run was handed
    handed: list[Mapping[str, object]] = field(default_factory=list)

    def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
        self.asked += 1
        self.requests.append(request)
        if isinstance(self.reply, Unanswered):
            return self.reply
        return RewriteReply(self.reply, AskCost(self.asked, tokens_left=self.left))

    def going(self) -> bool:
        return self.goes.pop(0)

    def blocked(self) -> str | None:
        return self.blocks.pop(0)

    def ask(self, asked: tuple[Branch | Fact, ...], given: GivenUp) -> Answer | None:
        self.asks.append(asked)
        return self.answer

    def pause(self, seconds: float) -> None:
        pass

    def note(self, note: RewriteNote) -> None:
        self.notes.append(note)

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        self.handed.append(dict(args))
        if self.ran is None:
            fork = Branch(
                ["==", "s", "'1e-30'"], False, Site(code.co_filename, HELD_LINE, HELD_COL)
            )
            return ExecutionResult(frozenset(), (fork,))
        return self.ran

    def build(self, code: types.CodeType, args: Mapping[str, object]) -> str:
        return "cannot fork"

    def run_input(self, seed: Seed, plan: Plan) -> InputRecord | Stop:
        return self.record


def tried(fake: Fake) -> Tried:
    return Asking(fake, GIVEN, ABOUT, ("s",), Kept()).tries(fake)


def failed(fake: Fake) -> list[str]:
    return [note.reason for note in fake.notes if isinstance(note, RewriteFailed)]


def test_an_input_that_takes_the_side_ends_the_tries_with_the_rewrite_kept() -> None:
    fake = Fake()

    assert tried(fake) == Tried(True, True)
    assert fake.asked == 1


def test_the_clock_pauses_for_the_model_s_wait_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(tries, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    built = tries.request_for

    def building(*args: Any) -> RewriteRequest:
        now[0] += 10.0
        return built(*args)

    @dataclass
    class Waits(Fake):
        paused: list[float] = field(default_factory=list)

        def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
            now[0] += 3.0
            return super().rewrite(request)

        def pause(self, seconds: float) -> None:
            self.paused.append(seconds)

    monkeypatch.setattr(tries, "request_for", building)
    fake = Waits(reply=Unanswered(Why.TIMED_OUT, "timed out", AskCost(1)))

    tried(fake)

    assert fake.paused == [3.0]


def test_an_ask_with_no_answer_ends_the_tries() -> None:
    skipped = Unanswered(Why.TIMED_OUT, "timed out", AskCost(1))
    fake = Fake(reply=skipped)

    assert tried(fake) == Tried(False, True, unanswered=skipped)


# llm-stuck-moment-needs-a-tool-that-can-ask-token-limit
def test_the_tries_say_when_the_last_reply_left_no_token() -> None:
    assert tried(Fake(left=0)) == Tried(True, True, spent=True)
    assert tried(Fake(left=5)).spent is False
    # a provider that does not say what is left leaves the limit unreached
    assert tried(Fake()).spent is False


@dataclass
class Replying(Fake):
    """A provider answering the n-th ask with the n-th of ``replies``."""

    replies: tuple[str, ...] = ()

    def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
        self.reply = self.replies[self.asked]
        return super().rewrite(request)


def test_a_reply_of_impossible_after_a_failed_try_ends_the_tries_and_runs_nothing() -> None:
    fake = Replying(replies=("it is impossible to say", "Impossible."), left=0)

    assert tried(fake) == Tried(False, True, impossible=True, spent=True)
    assert fake.asked == 2
    assert fake.notes == [
        RewriteFailed(SITE, 1, "the reply holds no expression"),
        RewriteImpossible(SITE, True),
    ]
    assert fake.handed == []
    assert fake.asks == []


def test_impossible_is_tried_as_the_expression_when_a_parameter_has_that_name() -> None:
    given = GivenUp(CONDITION, PLAN, Seed.of({"impossible": False}), MissWhy.TIMEOUT)
    fake = Fake(reply="impossible", answer=Sat({"impossible": True}))

    found = Asking(fake, given, ABOUT, ("impossible",), Kept()).tries(fake)

    assert found == Tried(True, True)
    assert fake.handed == [{"impossible": False}]
    assert fake.notes[0] == RewriteRead(SITE, "impossible")


def test_no_try_starts_once_the_run_stops_going() -> None:
    fake = Fake(goes=[False])

    assert tried(fake) == Tried(False, False)
    assert fake.asked == 0


def test_the_tries_say_all_failed_only_when_every_one_of_the_4_did() -> None:
    every = Fake(reply="no rewrite", left=0)
    # the run stops going before the fourth ask
    stopped = Fake(reply="no rewrite", goes=[True] * 3 + [False])

    assert tried(every) == Tried(False, True, all_failed=True, spent=True)
    assert tried(stopped) == Tried(False, True)
    assert (every.asked, stopped.asked) == (4, 3)


def test_a_rewrite_that_cannot_run_ends_the_tries_and_says_so() -> None:
    fake = Fake(ran="cannot fork")

    assert tried(fake) == Tried(False, True, ended="cannot fork")
    assert fake.notes == [RewriteRead(SITE, 's == "1e-30"'), RewriteSkipped(SITE, "cannot fork")]


def test_a_rewrite_that_cannot_run_ends_the_tries_before_any_ask() -> None:
    fake = Fake(blocks=["cannot fork"])

    assert tried(fake) == Tried(False, False, ended="cannot fork")
    assert fake.asked == 0
    assert fake.notes == [RewriteSkipped(SITE, "cannot fork")]


def test_a_rewrite_that_cannot_run_by_the_next_ask_ends_the_tries_unasked() -> None:
    fake = Fake(reply="no rewrite", blocks=[None, "cannot fork"])

    assert tried(fake) == Tried(False, True, ended="cannot fork")
    assert fake.asked == 1
    assert fake.notes[-1] == RewriteSkipped(SITE, "cannot fork")


def test_a_rewrite_is_handed_and_kept_with_exactly_the_names_it_reads() -> None:
    given = GivenUp(CONDITION, PLAN, Seed.of({"s": "0", "t": "1"}), MissWhy.TIMEOUT)
    kept = Kept()
    fake = Fake()

    assert Asking(fake, given, ABOUT, ("s", "t"), kept).tries(fake) == Tried(True, True)
    assert fake.handed == [{"s": "0"}]
    assert kept.rewrites[CONDITION].reads == ("s",)


def test_a_budget_spent_before_the_solver_asks_ends_the_tries() -> None:
    fake = Fake(goes=[True, False])

    assert tried(fake) == Tried(False, True, ended="budget spent")


def test_an_input_that_met_the_run_s_stop_ends_the_tries() -> None:
    fake = Fake(record=Stop(StopKind.BUDGET))

    assert tried(fake) == Tried(False, True, ended="budget spent")


def test_a_rewrite_that_raised_or_did_not_finish_fails_with_python_s_words() -> None:
    raised = Failure(FailureKind.TARGET_RAISED, "IndexError: string index out of range")
    fake = Fake(ran=ExecutionResult(frozenset(), (), failure=raised))
    tried(fake)
    timed_out = Fake(
        ran=ExecutionResult(frozenset(), (), failure=Failure(FailureKind.TIMEOUT, "past 5 s"))
    )
    tried(timed_out)

    assert failed(fake)[0] == "it raised on the input: IndexError: string index out of range"
    assert failed(timed_out)[0] == "it did not finish on the input: past 5 s"


def test_a_rewrite_the_input_already_meets_fails() -> None:
    fake = Fake(ran=ExecutionResult(frozenset(), (own(True),)))

    tried(fake)

    assert failed(fake) == ['the input {"s": "0"} already meets it, yet took the other side'] * 4


def test_a_try_s_reason_cuts_a_long_value_as_the_request_does() -> None:
    given = GivenUp(CONDITION, PLAN, Seed.of({"s": "x" * 5_000}), MissWhy.TIMEOUT)
    fake = Fake(ran=ExecutionResult(frozenset(), (own(True),)))

    Asking(fake, given, ABOUT, ("s",), Kept()).tries(fake)

    reason = failed(fake)[0]
    assert reason.endswith(" already meets it, yet took the other side")
    assert reason.count("x") <= VALUE_SIZE


def test_a_rewrite_with_no_fork_of_its_own_and_no_downgrade_reads_no_argument() -> None:
    fake = Fake(ran=ExecutionResult(frozenset(), ()))

    tried(fake)

    assert failed(fake)[0] == "it reads no argument"


def test_a_solver_that_fails_on_a_rewrite_fails_the_try() -> None:
    fake = Fake(answer=Error("cvc5 said no"))

    tried(fake)

    assert failed(fake)[0] == "the solver failed: cvc5 said no"


# llm-rewrite-retry-asks-for-one-exact-value-not-in-a-first-ask
def test_a_first_ask_carries_no_earlier_try() -> None:
    fake = Fake()

    tried(fake)

    assert fake.requests[0] == Asking(fake, GIVEN, ABOUT, ("s",), Kept()).first_request
    assert fake.requests[0].tries == ()


def test_a_reply_with_no_expression_is_quoted_cut_in_the_next_ask() -> None:
    fake = Fake(reply="prose " * 100)
    requests: list[RewriteRequest] = []
    answer = fake.rewrite

    def kept(request: RewriteRequest) -> RewriteReply | Unanswered:
        requests.append(request)
        return answer(request)

    fake.rewrite = kept  # type: ignore[method-assign]
    tried(fake)

    earlier = requests[1].tries[0]
    assert len(earlier.rewrite) == tries.QUOTED
    assert earlier.reason == "the reply holds no expression"


def test_a_value_json_cannot_write_is_said_as_python_writes_it() -> None:
    written = tries._written({"s": "0", "d": {(1, 2): 3}}, Kinds())
    assert written == '{"s": "0", "d": {(1, 2): 3}}'


def test_a_try_with_no_time_left_for_its_ask_ends_the_tries() -> None:
    fake = Fake(answer=None)

    assert tried(fake) == Tried(False, True, ended="budget spent")
    assert len(fake.asks) == 1


def held_fact(file: str) -> Fact:
    return Fact(["==", ["len", "s"], 5], True, Site(file, HELD_LINE, HELD_COL))


@dataclass
class WithFact(Fake):
    """The run around the tries, running each rewrite as recording a fact, then its own fork on
    the other side, both in its own file."""

    def run_rewrite(
        self, code: types.CodeType, args: Mapping[str, object]
    ) -> ExecutionResult | Unread | str:
        site = Site(code.co_filename, HELD_LINE, HELD_COL)
        fork = Branch(["==", "s", "'1e-30'"], False, site)
        return ExecutionResult(frozenset(), (fork,), facts=(held_fact(code.co_filename),))


def test_the_try_s_ask_holds_the_rewrite_s_own_forks_and_facts_alone() -> None:
    earlier = Branch(["==", ["float", "t"], 2.5], True, Site("m.py", 1, 7))
    known = Fact(["<", "t", "s"], True, Site("m.py", 1, 7))
    wanted = plan((earlier, FORK), facts=(known,))
    assert wanted is not None
    given = GivenUp(CONDITION, wanted, Seed.of({"s": "0", "t": "2.5"}), MissWhy.TIMEOUT)
    kept = Kept()
    rewrite = rewrite_code('t == "2.5"', ("s", "t"), "<rewrite m:1:7>")
    assert isinstance(rewrite, Rewrite)
    kept.keep(Condition(earlier.site, True), rewrite)
    fake = WithFact()

    Asking(fake, given, ABOUT, ("s", "t"), kept).tries(fake)

    assert fake.asks[0] == (held_fact(FILE), own(True))


# llm-rewrite-no-fork-counts-a-guarded-line
def test_a_no_fork_try_counts_an_input_that_runs_a_guarded_line() -> None:
    given = GivenUp(CONDITION, None, Seed.of({"s": "0"}), None, forks=(FORK,), lines=(3,))
    ran = Fake(record=InputRecord({"s": "1e-30"}, (), frozenset({2, 3})))
    missed = Fake(record=InputRecord({"s": "1e-29"}, (), frozenset({2})))

    assert Asking(ran, given, ABOUT, ("s",), Kept()).tries(ran) == Tried(True, True)
    Asking(missed, given, ABOUT, ("s",), Kept()).tries(missed)
    assert failed(missed)[0] == 'the input {"s": "1e-29"} ran none of the lines that side guards'


@dataclass
class Recording(Fake):
    """The run around the tries, keeping the input each solver ask starts from and each input it
    ran."""

    origins: list[Seed] = field(default_factory=list)
    seeds: list[Seed] = field(default_factory=list)

    def ask(self, asked: tuple[Branch | Fact, ...], given: GivenUp) -> Answer | None:
        self.origins.append(given.origin)
        return super().ask(asked, given)

    def run_input(self, seed: Seed, plan: Plan) -> InputRecord | Stop:
        self.seeds.append(seed)
        return super().run_input(seed, plan)


def test_a_plain_rewrite_asked_from_a_number_built_input_asks_without_the_number() -> None:
    origin = Seed.of({"s": "0"}).numbered(Built("n", {"s": ["str", "n"]}, SITE), 5)
    given = GivenUp(CONDITION, PLAN, origin, MissWhy.TIMEOUT)
    fake = Recording()

    found = Asking(fake, given, ABOUT, ("s",), Kept()).tries(fake)

    assert found == Tried(True, True)
    assert fake.origins
    assert all(seen.built is None and "n" not in seen.leaves for seen in fake.origins)
    assert all(seed.built is None and "n" not in seed.leaves for seed in fake.seeds)
    assert fake.requests[0].args == (("s", '"0"'),)
