"""Acceptance tests for the summarize-a-lost-call story through ``run()``, as versions of the
called function took formulas' place: as soon as an input records a run of a loss site, pyct asks
about the function it called, before the next pick, once per run, whether or not a line needs
it, also inside the standard library, and skips a function whose answer Python converts.

Each run has summaries on with a fake provider, its package intercepted with the recording of
each loop's runs and each input forked; no test calls a model.
"""

import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from pyct.config.budget import Budget
from pyct.config.limits import Limits
from pyct.core.foundation.branch import Site
from pyct.results.causes import WhyEntry
from pyct.results.llm_asks import AskCost, Unanswered, Why
from pyct.results.record import InputRecord, RunResult
from pyct.run import loop, stuck
from pyct.run import run as run_module
from pyct.run.isolation import Isolation
from pyct.run.run import run
from pyct.run.setup import Setup
from pyct.run.stuck import Handled, Kind, Moment, Outcome, Running, Stuck
from pyct.run.summaries import Summaries
from pyct.run.summary_asks import SummaryReply, SummaryRequest
from pyct.run.target import interception, load_target
from tests.acceptance.llm_summaries import (
    ONE_MOMENT,
    TOKENS,
    FakeSummaries,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import (
    LATE,
    MEASURED,
    POW,
    POW_WRONG,
    SHIFTED,
    WRAPPED,
    C,
    place,
    places,
)

LATE_SEED: dict[str, object] = {"s": "a", "n": 3}


@pytest.fixture
def moments(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The inputs the run had at each moment it held, counted as ``Stuck.hold`` is called."""
    held: list[int] = []
    hold = stuck.Stuck.hold

    def counted(self: stuck.Stuck, run: stuck.Running) -> None:
        held.append(len(run.records))
        hold(self, run)

    monkeypatch.setattr(stuck.Stuck, "hold", counted)
    return held


@pytest.fixture
def causes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The inputs the run had each time it worked out the causes of its missed lines, counted as
    ``Loop.causes``, the run's one call of the cause analysis, is called."""
    worked_out: list[int] = []
    causes_of = loop.Loop.causes

    def counted(self: loop.Loop, stop_at: float | None) -> object:
        worked_out.append(len(self.records))
        return causes_of(self, stop_at)

    monkeypatch.setattr(loop.Loop, "causes", counted)
    return worked_out


def plain(spec: str, seed: dict[str, object], limits: Limits) -> RunResult:
    """``spec`` from ``seed`` with no LLM tool."""
    setup = Setup(isolation=Isolation.IN_PROCESS)
    with interception(spec):
        return run(load_target(spec), seed, limits=limits, setup=setup)


# llm-summary-for-a-call-pyct-cannot-follow-asks-whether-or-not-a-line-needs-it
def test_pyct_asks_about_a_loss_no_missed_line_reads() -> None:
    provider = FakeSummaries([POW_WRONG])

    run_summaries(LATE, {"s": "a", "n": 3}, provider)

    assert place(53, 11) in places(provider)


# llm-summary-for-a-call-pyct-cannot-follow-asks-once-per-run
def test_pyct_asks_about_a_loss_once_in_a_run_whose_every_input_records_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeSummaries([POW_WRONG])
    turns: list[int] = []
    between = Summaries.between

    def counted(self: Summaries, run: Running) -> None:
        turns.append(len(provider.records))
        between(self, run)

    monkeypatch.setattr(Summaries, "between", counted)

    done = run_summaries(SHIFTED, [{"n": 3}, {"n": 9}], provider, Limits(budget=Budget(5)))

    assert len(turns) >= 2
    assert all(record.losses for record in done.records)
    assert places(provider) == [place(11, 11)]


# llm-summary-for-a-call-pyct-cannot-follow-asks-once-per-run, once no line is left to win
def test_pyct_asks_about_no_loss_once_every_line_is_covered() -> None:
    provider = FakeSummaries([POW_WRONG])

    done = run_summaries(SHIFTED, [{"n": 3}, {"n": 30}], provider, Limits(budget=Budget(5)))

    assert all(record.losses for record in done.records)
    assert provider.requests == []


# llm-summary-for-a-call-pyct-cannot-follow-asks-at-a-library-site
def test_pyct_asks_about_a_loss_inside_the_standard_library() -> None:
    provider = FakeSummaries([POW_WRONG])
    lines = Path(textwrap.__file__).read_text(encoding="utf-8").splitlines()
    line = next(at for at, text in enumerate(lines, start=1) if "text.expandtabs(" in text)
    col = lines[line - 1].index("text.expandtabs(")

    run_summaries(WRAPPED, {"s": "a\tb"}, provider)

    [request] = [each for each in provider.requests if each.place == f"textwrap:{line}:{col}"]
    assert request.function == "builtins.str.expandtabs"


# llm-summary-for-a-call-pyct-cannot-follow-skipped-answer-python-converts
def test_a_function_whose_answer_python_converts_gets_no_ask_and_is_said_once() -> None:
    provider = FakeSummaries([POW_WRONG])

    done = run_summaries(MEASURED, [{"s": '{"k": 1}'}, {"s": '{"k": 2}'}], provider)

    skipped = [line for line in done.llm_said() if "skipped: Python converts its answer" in line]
    assert skipped == ["llm: version of builtins.str.__len__ skipped: Python converts its answer"]
    assert not [each for each in provider.requests if each.place.startswith("json.")]


class Waiting(FakeSummaries):
    """A fake whose every ask waits ``seconds`` for its reply."""

    seconds = 2.0

    def summarize(self, request: SummaryRequest) -> SummaryReply:
        time.sleep(self.seconds)
        reply = super().summarize(request)
        assert isinstance(reply, SummaryReply)
        return reply


# llm-summary-for-a-call-pyct-cannot-follow-wait-not-counted
def test_the_wait_for_a_loss_site_s_reply_is_added_back_to_the_budget() -> None:
    provider = Waiting([POW])
    started = time.monotonic()

    done = run_summaries(SHIFTED, {"n": 3}, provider, Limits(budget=Budget(10)))

    assert provider.requests
    deadline = done.result.deadline
    assert deadline is not None
    assert deadline - started >= 10 + Waiting.seconds


@dataclass
class FakeGuesses:
    """A guesses tool that keeps the entries each moment hands it and skips each."""

    handed: list[tuple[int, tuple[WhyEntry, ...]]] = field(default_factory=list)
    kind: Kind = Kind.GUESSES
    can_ask: bool = True

    def take(self, entries: tuple[WhyEntry, ...], moment: Moment) -> Handled:
        self.handed.append((moment.number, entries))
        return Handled(tuple(Outcome.SKIPPED for _ in entries), asked=False)

    def heard(self, record: InputRecord, number: int) -> None:
        pass

    def waiting(self, moment: Moment) -> bool:
        return False


# llm-rewrite-no-fork-no-source-goes-to-guesses-with-rewrites-off
def test_with_rewrites_off_guesses_take_an_entry_with_no_source_at_the_first_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guesses = FakeGuesses()
    monkeypatch.setattr(
        run_module,
        "Stuck",
        lambda tools, **kwargs: Stuck([*tools, guesses], **kwargs),
    )
    handed: list[tuple[WhyEntry, ...]] = []
    take = Summaries.take

    def kept(self: Summaries, entries: tuple[WhyEntry, ...], moment: Moment) -> Handled:
        handed.append(entries)
        return take(self, entries, moment)

    monkeypatch.setattr(Summaries, "take", kept)

    run_summaries(LATE, {"s": "a", "n": 3}, FakeSummaries([POW_WRONG]))

    assert handed == []
    [(number, (entry,))] = guesses.handed
    assert number == 1
    assert entry.condition is not None
    assert (entry.condition.site, entry.sources) == (Site(C, 51, 7), ())


# llm-stuck-moment-needs-a-tool-that-can-ask-token-limit
def test_no_moment_comes_once_a_loss_site_s_ask_reached_the_token_limit(
    causes: list[int],
) -> None:
    # a version that fails its check
    provider = FakeSummaries([POW_WRONG], limit=sum(TOKENS))

    done = run_summaries(LATE, LATE_SEED, provider)

    assert places(provider) == [place(53, 11)]
    assert causes == []
    alone = plain(LATE, LATE_SEED, ONE_MOMENT)
    assert done.result.stopped == alone.stopped
    assert [record.args for record in done.records] == [record.args for record in alone.records]


# llm-stuck-moment-needs-a-tool-that-can-ask-after-a-failed-ask
def test_a_moment_comes_after_a_loss_site_s_ask_that_failed(moments: list[int]) -> None:
    failed = Unanswered(Why.PROVIDER, "provider error 500", AskCost(1))
    provider = FakeSummaries([failed, POW_WRONG])

    done = run_summaries(LATE, LATE_SEED, provider)

    assert places(provider) == [place(53, 11)]
    assert "llm: summaries ask skipped: provider error 500" in done.said
    assert moments
    assert provider.inputs_then[0] <= moments[0]
