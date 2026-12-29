"""The summaries tool's turn between passes: it notes each called function an input first records a
run of, and asks for a version of each once per run, in the order noted, while it can still ask,
skipping the functions a version cannot stand for; given records made by hand."""

import dataclasses
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import pytest

from pyct.core.entry.in_use import VERSIONS_IN_USE
from pyct.core.foundation.branch import Callee, Changed, GoingIn, LossKind, LossRun, Site
from pyct.results.causes import Condition, Reason, Source, SourceKind, WhyEntry
from pyct.results.coverage import Scope
from pyct.results.llm_asks import AskCost, SummaryState
from pyct.results.record import InputRecord, Stop, StopKind
from pyct.run import model_runs
from pyct.run.notes import Note, VersionSkipped
from pyct.run.stuck import Moment, Outcome
from pyct.run.summaries import Summaries, VersionPlaces
from pyct.run.summary_asks import SummaryReply, SummaryRequest
from pyct.run.target import load_target
from pyct.run.tell import Tell, Told
from pyct.run.token_limit import TokenLimit
from tests.unit.run.test_summaries import (
    FILE,
    POW,
    POW_NAME,
    WRONG,
    Run,
    binned,
    record,
    shift,
)

# a run of `bin` on line 22, then one of int's `__pow__` on line 36
TWO = record(binned(22, 8, 3), shift(36, 8, 3, 1))


@dataclass
class Fake:
    """Answers each ask with ``code``, its cost leaving ``left`` tokens, and keeps each request."""

    code: str = POW
    left: int | None = None
    requests: list[SummaryRequest] = field(default_factory=list)

    def summarize(self, request: SummaryRequest) -> SummaryReply:
        self.requests.append(request)
        return SummaryReply(self.code, AskCost(1, 10, 10, tokens_left=self.left))


@pytest.fixture(autouse=True)
def one_thread(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """pyct's process as a run has it, one thread; core's table of versions in use is left
    empty."""
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    yield
    VERSIONS_IN_USE.clear()


def tool(fake: Fake, notes: list[Note], limit: TokenLimit | None = None) -> Summaries:
    told = Told(scope=Scope.of_module(FILE), tell=Tell(noted=notes.append))
    target = load_target("targets.summaries.calls::deep")
    return Summaries(fake, target, told, limit, places=VersionPlaces(lambda: True))


def heard(summaries: Summaries, records: Sequence[InputRecord]) -> Run:
    for number, each in enumerate(records, start=1):
        summaries.heard(each, number)
    return Run(records)


def places(fake: Fake) -> list[str]:
    return [request.place for request in fake.requests]


def test_each_function_an_input_recorded_is_asked_about_once_in_the_order_recorded() -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)

    run = heard(summaries, [TWO])
    summaries.between(run)
    summaries.between(heard(summaries, [TWO, TWO]))

    assert [request.function for request in fake.requests] == ["builtins.bin", POW_NAME]
    assert places(fake) == ["builtins.bin", POW_NAME]
    assert len(run.paused) == 2


def test_a_function_a_later_input_first_records_is_asked_about_at_the_next_turn() -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    first = record(shift(36, 8, 3, 1))

    summaries.between(heard(summaries, [first]))
    summaries.between(heard(summaries, [first, record(binned(22, 8, 9))]))

    assert places(fake) == [POW_NAME, "builtins.bin"]


def test_no_ask_starts_once_the_token_limit_is_reached() -> None:
    fake, notes = Fake(left=0), []
    limit = TokenLimit()
    summaries = tool(fake, notes, limit)

    summaries.between(heard(summaries, [TWO]))

    assert places(fake) == ["builtins.bin"]
    assert limit.reached
    assert not summaries.can_ask


def test_no_ask_starts_once_the_run_met_a_stop() -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    run = heard(summaries, [TWO])
    run.stopped = Stop(StopKind.BUDGET)

    summaries.between(run)

    assert fake.requests == []


def test_a_version_in_use_is_listed_with_its_function_and_every_site_in_code_order() -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)

    summaries.between(heard(summaries, [record(shift(37, 8, 13, 2), shift(38, 8, 13, 3))]))

    [state] = summaries.states()
    assert (state.function, state.state, state.checked_on) == (POW_NAME, SummaryState.IN_USE, 2)
    assert state.sites == (Site(FILE, 37, 8), Site(FILE, 38, 8))
    assert state.version == POW


def answering(answer: str) -> LossRun:
    """A run of the function ``m.f`` on a tracked 3 whose answer has the JSON text ``answer``."""
    return LossRun(
        Site(FILE, 37, 8),
        "f",
        LossKind.CALL,
        (GoingIn("arg1", "3", tracked=True),),
        (Changed("answer", answer),),
        Callee("m", "f"),
    )


@pytest.mark.parametrize("answer", ["[0.25, 3.0]", '["a", "b"]', '[1, "a", true]', "[]"])
def test_a_function_whose_answer_is_a_tuple_or_list_of_answers_gets_an_ask(answer: str) -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)

    summaries.between(heard(summaries, [record(answering(answer))]))

    assert places(fake) == ["m.f"]


@pytest.mark.parametrize(
    ("run", "name", "reason"),
    [
        pytest.param(
            shift(37, 8, 3, 2, "__index__"),
            "builtins.int.__index__",
            "Python converts its answer",
            id="converts",
        ),
        pytest.param(
            answering("[[1]]"),
            "m.f",
            "the answer is a list that holds a list",
            id="a list in a list",
        ),
        pytest.param(
            answering("[1, null]"),
            "m.f",
            "the answer is a list that holds None",
            id="None in a list",
        ),
    ],
)
def test_a_function_a_version_cannot_stand_for_is_skipped_and_said_once(
    run: LossRun, name: str, reason: str
) -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)

    summaries.between(heard(summaries, [record(run)]))
    summaries.between(heard(summaries, [record(run), record(run)]))

    assert fake.requests == []
    assert notes == [VersionSkipped(name, reason)]


def test_a_function_is_skipped_while_pyct_s_process_runs_a_second_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 2)
    fake, notes = Fake(), []
    summaries = tool(fake, notes)

    summaries.between(heard(summaries, [record(shift(37, 8, 3, 2))]))

    assert fake.requests == []
    assert notes == [VersionSkipped(POW_NAME, "cannot fork")]


def moment_of(summaries: Summaries, run: Run, *entries: WhyEntry) -> tuple[Outcome, ...]:
    return summaries.take(entries, Moment(1, entries, run)).outcomes


def lost_at(line: int, col: int) -> WhyEntry:
    """An entry whose condition reads the value lost at the shift at the line and column."""
    lost = Source(SourceKind.LOST, "n", Site(FILE, line, col), call="__pow__")
    condition = Condition(Site(FILE, 41, 7), True)
    return WhyEntry(FILE, (42,), Reason.NO_FORK, condition=condition, sources=(lost,))


NO_SOURCE = WhyEntry(FILE, (42,), Reason.NO_FORK, condition=Condition(Site(FILE, 41, 7), True))


def test_an_entry_whose_function_is_checked_is_taken_and_no_ask_is_sent() -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    run = heard(summaries, [record(shift(36, 8, 13, 2), shift(37, 8, 13, 2))])
    summaries.between(run)

    outcomes = moment_of(summaries, run, lost_at(37, 8), NO_SOURCE)

    assert outcomes == (Outcome.TOOK, Outcome.GAVE_UP)
    assert len(fake.requests) == 1


def test_an_entry_whose_function_was_refused_or_skipped_is_given_up() -> None:
    fake, notes = Fake(WRONG), []
    summaries = tool(fake, notes)
    run = heard(summaries, [record(shift(36, 8, 3, 1), shift(37, 8, 3, 2, "__index__"))])
    summaries.between(run)

    outcomes = moment_of(summaries, run, lost_at(36, 8), lost_at(37, 8))

    assert outcomes == (Outcome.GAVE_UP, Outcome.GAVE_UP)


def test_an_entry_is_skipped_while_its_function_waits_for_its_turn() -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    run = heard(summaries, [record(shift(36, 8, 3, 1))])

    outcomes = moment_of(summaries, run, lost_at(36, 8), NO_SOURCE)

    assert outcomes == (Outcome.SKIPPED, Outcome.SKIPPED)
    assert fake.requests == []


SIZED = "helper.grow"


def grown(*, kept: bool, line: int = 37) -> LossRun:
    """A run of ``SIZED`` at the line, with the values going in ``kept`` or none."""
    ins = (GoingIn("arg1", "[1]", tracked=True),) if kept else ()
    changed = (Changed("answer", "7"),)
    return LossRun(
        Site(FILE, line, 8), "grow", LossKind.CALL, ins, changed, Callee("helper", "grow")
    )


def unfit(words: str) -> LossRun:
    return LossRun(
        Site(FILE, 38, 8), "grow", LossKind.CALL, (), (), Callee("helper", "grow"), words
    )


@pytest.mark.parametrize("first", [False, True], ids=["no values first", "values first"])
def test_a_function_with_a_run_that_kept_values_is_asked_about_once(first: bool) -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    records = [record(grown(kept=first)), record(grown(kept=not first))]

    summaries.between(heard(summaries, records[:1]))
    summaries.between(heard(summaries, records))
    summaries.close()

    assert places(fake) == [SIZED]
    assert not any(isinstance(note, VersionSkipped) for note in notes)


@pytest.mark.parametrize(
    ("runs", "reason"),
    [
        pytest.param((grown(kept=False),), "no recorded run", id="no values"),
        pytest.param((unfit("None"), grown(kept=False)), "the answer is None", id="unfit first"),
        pytest.param((grown(kept=False), unfit("None")), "no recorded run", id="no values first"),
    ],
)
def test_a_function_with_no_run_to_ask_about_is_said_once_as_the_run_ends(
    runs: tuple[LossRun, ...], reason: str
) -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    records = [record(each) for each in runs]

    summaries.between(heard(summaries, records))
    assert notes == []
    summaries.close()

    assert fake.requests == []
    assert notes == [VersionSkipped(SIZED, reason)]


def test_a_kept_version_is_looked_up_once_a_run_keeps_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    looked: list[str] = []
    monkeypatch.setattr(summaries, "from_cache", lambda function, run: looked.append(function.name))
    records = [record(grown(kept=False)), record(grown(kept=True))]

    summaries.between(heard(summaries, records[:1]))
    assert looked == []
    summaries.between(heard(summaries, records))

    assert looked == [SIZED]


def test_a_site_whose_runs_kept_no_values_names_its_function_once_another_keeps_them() -> None:
    fake, notes = Fake(), []
    summaries = tool(fake, notes)
    without, with_values = Site(FILE, 39, 8), Site(FILE, 37, 8)

    summaries.heard(record(grown(kept=False, line=39)), 1)
    before = summaries.calls.came(without)
    summaries.heard(record(grown(kept=True)), 2)

    # no turn is waited for until a run keeps values; then both sites wait with the function
    assert before is Outcome.GAVE_UP
    assert summaries.calls.came(without) is summaries.calls.came(with_values) is Outcome.SKIPPED


def test_an_unfit_run_with_values_is_none_of_the_calls_asked_about() -> None:
    held = (GoingIn("arg1", "[9]", tracked=True),)
    named = dataclasses.replace(unfit("None"), going_in=held, call="helper.grow(_)")
    fake = Fake()
    summaries = tool(fake, [])
    records = [record(grown(kept=True), named)]

    summaries.between(heard(summaries, records))
    summaries.close()

    [request] = fake.requests
    assert request.calls == ("grow([1]) -> 7",)
