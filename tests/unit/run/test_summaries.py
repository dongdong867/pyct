"""The summaries tool's ask for a called function's version and what a stuck moment hands back:
the runs an ask shows, how its reply is read and checked, what the summary line lists for the
function, and the outcome of each entry, given records made by hand."""

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from pyct.binding.bind import Seed
from pyct.branches.plan import Plan
from pyct.core.entry.in_use import VERSIONS_IN_USE
from pyct.core.foundation.branch import (
    Branch,
    Callee,
    Changed,
    GoingIn,
    LossKind,
    LossRun,
    Site,
)
from pyct.results.causes import Condition, Reason, Source, SourceKind, WhyEntry
from pyct.results.coverage import Scope
from pyct.results.llm_asks import AskCost, SummaryState, Unanswered, VersionSummary, Why
from pyct.results.record import InputRecord, Stop
from pyct.results.record import Source as RecordSource
from pyct.run import call_summaries, model_runs, summaries
from pyct.run.bounds import Bounds
from pyct.run.notes import (
    AskSkipped,
    Note,
    VersionChecked,
    VersionRead,
    VersionRefused,
    VersionSkipped,
)
from pyct.run.stuck import Handled, Moment, Outcome
from pyct.run.summaries import Summaries, SummaryReply, SummaryRequest, VersionPlaces
from pyct.run.summary_outcomes import FunctionState
from pyct.run.summary_runs import shown_runs
from pyct.run.target import load_target
from pyct.run.tell import Ask, Tell, Told
from pyct.run.version_checks import AskedRun, CompleteRun
from tests.acceptance.harness import REPO_ROOT

FILE = str(REPO_ROOT / "targets" / "summaries" / "calls.py")
SHIFTED = "targets.summaries.calls::shifted"
# `pow(n, 1, 4)` in `_quarter`, which `shifted` calls
SITE = Site(FILE, 11, 11)
STUCK = str(REPO_ROOT / "targets" / "why" / "stuck.py")
LOOP = Site(STUCK, 10, 4)
CALL = Site(STUCK, 26, 7)
COUNTS = "targets.why.stuck::counts"
POW_NAME = "builtins.int.__pow__"
POW = "def p(self, other, mod=None):\n    return self ** other % mod\n"
WRONG = "def p(self, other, mod=None):\n    return self * self\n"


def shift(line: int, col: int, n: int, by: int, name: str = "__pow__") -> LossRun:
    """A run of ``pow(n, 1, 2**by)`` at the line and column of ``calls.py``, which runs int's
    method ``name``."""
    going_in = (
        GoingIn("arg1", str(n), tracked=True),
        GoingIn("arg2", "1", tracked=False),
        GoingIn("arg3", str(2**by), tracked=False),
    )
    return LossRun(
        Site(FILE, line, col),
        name,
        LossKind.OPERATION,
        going_in,
        (Changed("answer", str(n % 2**by)),),
        Callee("builtins", f"int.{name}"),
    )


def quartered(n: int) -> LossRun:
    """A run of the site `SITE` on ``n``."""
    return shift(SITE.line, SITE.col, n, 2)


def binned(line: int, col: int, n: int) -> LossRun:
    """A run of ``bin(n)`` at the line and column of ``calls.py``."""
    return LossRun(
        Site(FILE, line, col),
        "bin",
        LossKind.CALL,
        (GoingIn("arg1", str(n), tracked=True),),
        (Changed("answer", f'"{bin(n)}"'),),
        Callee("builtins", "bin"),
    )


def record(*runs: LossRun) -> InputRecord:
    return InputRecord(args={"n": 3}, forks=(), covered_lines=frozenset(), losses=runs)


def entry(*sources: Source, line: int = 14) -> WhyEntry:
    condition = Condition(Site(STUCK, line - 1, 7), True)
    return WhyEntry(STUCK, (line,), Reason.NO_FORK, condition=condition, sources=sources)


LOOPED = Source(SourceKind.LOOP, "t", LOOP)
# an entry whose condition reads the answer of the site `SITE`
LOST = WhyEntry(
    FILE,
    (16,),
    Reason.NO_FORK,
    condition=Condition(Site(FILE, 15, 7), True),
    sources=(Source(SourceKind.LOST, "k", SITE, call="__pow__"),),
)


@dataclass
class Run:
    """The run as a moment sees it, its records made by hand. It keeps each input a tool runs,
    with its source, and adds none to its records."""

    records: Sequence[InputRecord]
    bounds: Bounds = field(default_factory=Bounds)
    stopped: Stop | None = None
    paused: list[float] = field(default_factory=list)
    ran: list[tuple[Seed, RecordSource, Plan | None]] = field(default_factory=list)

    def causes(self, stop_at: float | None) -> tuple[WhyEntry, ...]:
        return ()

    def run_input(
        self, seed: Seed, source: RecordSource, wanted: Plan | None = None
    ) -> InputRecord | Stop:
        self.ran.append((seed, source, wanted))
        return InputRecord(args=seed.args, forks=(), covered_lines=frozenset(), source=source)

    def tell_ask(self, ask: Ask) -> None:
        raise AssertionError("summaries ask no solver")

    def pause(self, seconds: float) -> None:
        self.paused.append(seconds)


@dataclass
class Fake:
    """Answers each ask with ``answer`` and keeps each request."""

    answer: SummaryReply | Unanswered = SummaryReply("", AskCost(1), ignored="no code block")
    requests: list[SummaryRequest] = field(default_factory=list)

    def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered:
        self.requests.append(request)
        return self.answer


@pytest.fixture(autouse=True)
def one_thread(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """pyct's process as a run has it, one thread; core's table of versions in use is left
    empty."""
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    yield
    VERSIONS_IN_USE.clear()


def apart() -> bool:
    """Where a tool built here is told the run's inputs run: each in a process of its own, so
    that summaries ask about a called function."""
    return True


def tool_of(fake: Fake, notes: list[Note], spec: str = SHIFTED) -> Summaries:
    told = Told(scope=Scope.of_module(FILE), tell=Tell(noted=notes.append))
    return Summaries(fake, load_target(spec), told, places=VersionPlaces(apart))


def turned(fake: Fake, run: Run) -> tuple[Summaries, list[Note]]:
    """A tool that heard each of the run's records, then gave its functions their turn."""
    notes: list[Note] = []
    tool = tool_of(fake, notes)
    for number, each in enumerate(run.records, start=1):
        tool.heard(each, number)
    tool.between(run)
    return tool, notes


def taken(tool: Summaries, run: Run, *entries: WhyEntry) -> Handled:
    return tool.take(entries, Moment(1, entries, run))


def listed(
    version: str | None, state: SummaryState, checked_on: int | None = None
) -> tuple[VersionSummary, ...]:
    """Int's `__pow__`, at the site `SITE`, as the summary line lists it."""
    return (VersionSummary(POW_NAME, (SITE,), state, checked_on, version),)


def test_the_clock_pauses_for_the_model_s_wait_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(summaries, "time", SimpleNamespace(monotonic=lambda: now[0]))
    picked = call_summaries.shown_runs

    def picking(runs: Sequence[CompleteRun]) -> tuple[AskedRun, ...]:
        now[0] += 10.0
        return picked(runs)

    class Waits(Fake):
        def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered:
            now[0] += 3.0
            return super().summarize(request)

    monkeypatch.setattr(call_summaries, "shown_runs", picking)
    run = Run([record(quartered(3))])

    turned(Waits(), run)

    assert run.paused == [3.0]


def test_an_entry_that_names_a_call_no_input_recorded_is_given_up_with_no_ask() -> None:
    lost = Source(SourceKind.LOST, "x", CALL, call="bin")
    notes: list[Note] = []
    tool = tool_of(fake := Fake(), notes, COUNTS)

    handled = taken(tool, Run([record()]), entry(lost))

    assert fake.requests == []
    assert handled == Handled((Outcome.GAVE_UP,), asked=False)
    assert notes == []


def test_an_entry_that_names_only_a_loop_is_given_up_with_no_ask() -> None:
    notes: list[Note] = []
    told = Told(scope=Scope.of_module(STUCK), tell=Tell(noted=notes.append))
    tool = Summaries(fake := Fake(), load_target(COUNTS), told, places=VersionPlaces(apart))
    lost = LossRun(
        CALL, "bin", LossKind.CALL, (GoingIn("arg1", "3", True),), (Changed("answer", '"0b11"'),)
    )
    waiting = InputRecord(args={}, forks=(), covered_lines=frozenset(), losses=(lost,))

    alone = tool.take((entry(LOOPED),), Moment(1, (), Run([])))
    tool.heard(waiting, 1)
    beside = tool.take((entry(LOOPED),), Moment(2, (), Run([waiting])))

    assert fake.requests == []
    assert alone == Handled((Outcome.GAVE_UP,), asked=False)
    assert beside == Handled((Outcome.SKIPPED,), asked=False)
    assert notes == []


def test_a_failed_ask_is_said_and_gives_the_entry_up() -> None:
    failed = Unanswered(Why.TIMED_OUT, "timed out after 30 s", AskCost(1))
    run = Run([record(quartered(3))])

    tool, notes = turned(Fake(failed), run)

    assert notes == [AskSkipped("rewrites", "timed out after 30 s")]
    assert taken(tool, run, LOST) == Handled((Outcome.GAVE_UP,), asked=False)


def test_a_function_whose_ask_got_no_answer_is_listed_with_no_version() -> None:
    failed = Unanswered(Why.TIMED_OUT, "timed out after 30 s", AskCost(2))

    tool, _ = turned(Fake(failed), Run([record(quartered(3))]))

    assert tool.states() == listed(None, SummaryState.UNANSWERED)


def test_a_function_whose_reply_held_no_code_block_is_listed_as_failed() -> None:
    tool, _ = turned(Fake(), Run([record(quartered(3))]))

    assert tool.states() == listed(None, SummaryState.FAILED)


def test_the_token_limit_ends_the_asks_unsaid() -> None:
    limit = Unanswered(Why.LIMIT, "token limit reached", AskCost(1))

    tool, notes = turned(fake := Fake(limit), Run([record(quartered(3), binned(22, 8, 3))]))

    assert len(fake.requests) == 1
    assert notes == []
    assert not tool.can_ask


def test_a_function_whose_only_ask_met_the_token_limit_is_not_listed() -> None:
    limit = Unanswered(Why.LIMIT, "token limit reached", AskCost(1))

    tool, _ = turned(Fake(limit), Run([record(quartered(3))]))

    assert tool.states() == ()


def going(n: str, answer: str = "0") -> AskedRun:
    return AskedRun((GoingIn("arg1", n, True),), (Changed("answer", answer),))


def asked(*runs: AskedRun) -> tuple[CompleteRun, ...]:
    """The runs, each of input 1."""
    return tuple(CompleteRun(1, each) for each in runs)


def test_the_runs_shown_put_distinct_values_going_in_first_then_distinct_answers() -> None:
    # the last run's values going in are held back: its answer is its own
    runs = [going("1"), going("1"), going("1", "1"), going("2"), going("3", "7")]

    assert shown_runs(asked(*runs)) == (going("1"), going("2"), going("1", "1"), going("1"))


def test_the_runs_shown_are_ten_at_most() -> None:
    runs = [going(str(at)) for at in range(1, 13)]

    shown = shown_runs(asked(*runs))

    assert [each.going_in[0].value for each in shown] == [str(at) for at in range(1, 11)]


def test_a_checked_version_takes_the_entry_and_comes_into_use_for_its_function() -> None:
    run = Run([record(quartered(3)), record(quartered(13))])

    tool, notes = turned(Fake(SummaryReply(POW, AskCost(1))), run)

    assert notes == [VersionRead(POW_NAME, POW), VersionChecked(POW_NAME, 2, 1)]
    in_use = SummaryState.IN_USE
    assert tool.functions[POW_NAME] == FunctionState(
        POW_NAME, version=POW, checked_on=2, last=in_use
    )
    assert tool.states() == listed(POW, in_use, 2)
    assert set(VERSIONS_IN_USE) == {POW_NAME}
    assert taken(tool, run, LOST) == Handled((Outcome.TOOK,), asked=False)


def test_a_refused_version_gives_the_entry_up_and_is_said_with_its_reason() -> None:
    run = Run([record(quartered(3))])

    tool, notes = turned(Fake(SummaryReply(WRONG, AskCost(3))), run)

    reason = "int.__pow__(3, 1, 4) was 3, the version gave 9"
    assert notes[-1] == VersionRefused(POW_NAME, reason)
    assert tool.functions[POW_NAME].checked_on is None
    assert tool.states() == listed(None, SummaryState.FAILED)
    assert taken(tool, run, LOST) == Handled((Outcome.GAVE_UP,), asked=False)


def test_a_check_that_cannot_run_skips_the_function_at_its_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Thread(Fake):
        def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered:
            monkeypatch.setattr(model_runs, "running", lambda: 2)
            return super().summarize(request)

    tool, notes = turned(Thread(SummaryReply(POW, AskCost(1))), Run([record(quartered(3))]))

    assert notes[-1] == VersionSkipped(POW_NAME, "cannot fork")
    assert tool.states() == listed(None, SummaryState.UNCHECKED)


def test_a_check_the_run_s_deadline_ends_skips_the_function() -> None:
    slow = "def p(self, other, mod=None):\n    return math.factorial(10 ** 7)\n"
    # a second, so a busy machine asks and starts the check before the deadline
    run = Run([record(quartered(3))], bounds=Bounds(until=time.monotonic() + 1))

    tool, notes = turned(Fake(SummaryReply(slow, AskCost(1))), run)

    assert notes[-1] == VersionSkipped(POW_NAME, "the run's budget ran out")
    assert tool.states() == listed(None, SummaryState.UNCHECKED)


# llm-stuck-moment-needs-a-tool-that-can-ask-token-limit
@pytest.mark.parametrize(
    ("answer", "can_ask"),
    [
        (SummaryReply(POW, AskCost(1, tokens_left=5)), True),
        (SummaryReply(POW, AskCost(1, tokens_left=0)), False),
        (SummaryReply(POW, AskCost(1)), True),
        (Unanswered(Why.PROVIDER, "provider error 500", AskCost(1, tokens_left=5)), True),
        (Unanswered(Why.LIMIT, "token limit reached", AskCost(1)), False),
    ],
    ids=["tokens left", "none left", "left unknown", "failed ask", "limit"],
)
def test_summaries_can_ask_until_an_answer_leaves_no_token(
    answer: SummaryReply | Unanswered, can_ask: bool
) -> None:
    notes: list[Note] = []
    tool = tool_of(Fake(answer), notes)
    assert tool.can_ask is True
    run = Run([record(quartered(3))])
    tool.heard(run.records[0], 1)

    tool.between(run)

    assert tool.can_ask is can_ask


def test_a_timed_out_function_s_entry_is_given_up() -> None:
    run = Run([record(quartered(3)), record(quartered(13))])
    tool, _ = turned(Fake(SummaryReply(POW, AskCost(1))), run)
    fork = Branch(["==", "k", 2], False, Site(FILE, 16, 7), versions=frozenset({POW_NAME}))

    tool.timed_out(fork)

    assert taken(tool, run, LOST) == Handled((Outcome.GAVE_UP,), asked=False)
