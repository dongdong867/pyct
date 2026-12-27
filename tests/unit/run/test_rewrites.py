"""The rewrites tool in a run: a rewrite runs only in a forked child, an ask past the token limit
ends every later ask, and a kept rewrite whose ask gives no input leaves the plan's own ask."""

import json
import sys
import time
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from pyct.binding.bind import Seed
from pyct.branches.plan import plan
from pyct.config.budget import Budget
from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.config.solver_timeout import SolverTimeout
from pyct.core.foundation.branch import Branch, Site
from pyct.llm.rewrites import request_text
from pyct.results.causes import Condition, Reason, WhyEntry
from pyct.results.coverage import Scope
from pyct.results.llm_asks import AskCost, Unanswered, Why
from pyct.results.record import InputRecord, MissWhy, Source
from pyct.rewrite.ask import GivenUp
from pyct.rewrite.condition import Rewrite, rewrite_code
from pyct.rewrite.notes import RewriteGivenUp, RewriteImpossible
from pyct.rewrite.provider import RewriteReply, RewriteRequest
from pyct.run import loop as loop_module
from pyct.run import model_runs
from pyct.run import rewrites as rewrites_module
from pyct.run.loop import Solved
from pyct.run.model_runs import Building
from pyct.run.notes import Note
from pyct.run.process import InputStartError
from pyct.run.rewrites import Rewrites, _Around, _Child
from pyct.run.stuck import Handled, Moment, Outcome
from pyct.run.target import Target, interception, load_target
from pyct.run.tell import Ask, Tell, Told
from pyct.solver.answer import Answer, Sat, Timeout, Unsat
from tests.acceptance.harness import REPO_ROOT
from tests.acceptance.llm_rewrites import TOKENS, FakeRewrites, file_of, llm_said, run_rewrites

TEXT = "targets.rewrites.text::exponent"
COUNTED = "targets.rewrites.counted::exponent"
# limits under which `loops` would be stuck after 5 inputs, again after 5 more, and stop soon after
LONG = Limits(budget=Budget(60), plateau=Plateau(20), solver_timeout=SolverTimeout(1.0))


@pytest.fixture(autouse=True)
def _cache(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    monkeypatch.setenv("PYCT_CACHE_DIR", str(tmp_path))


def loaded(spec: str) -> Target:
    """The target, its package substituted as a run's owner loads it, so a later run in this
    process meets the module as it would have loaded it."""
    with interception(spec):
        return load_target(spec)


def test_a_condition_beside_a_second_thread_is_skipped_before_any_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 2)
    provider = FakeRewrites(['s == "1e-30"'])

    ran = run_rewrites(TEXT, {"s": "0"}, provider)

    at = f"llm: summary for {file_of('text')}:2:7"
    assert llm_said(ran.said) == [f"{at} skipped: cannot fork"]
    assert provider.requests == []


@dataclass
class StartsAThread(FakeRewrites):
    """A provider during whose wait pyct's process starts a second thread."""

    started: Callable[[], None] = lambda: None

    def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
        self.started()
        return super().rewrite(request)


def test_a_thread_started_during_the_ask_skips_the_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    provider = StartsAThread(
        ['s == "1e-30"'], started=lambda: monkeypatch.setattr(model_runs, "running", lambda: 2)
    )

    ran = run_rewrites(TEXT, {"s": "0"}, provider)

    at = f"llm: summary for {file_of('text')}:2:7"
    assert llm_said(ran.said) == [f'{at}: s == "1e-30"', f"{at} skipped: cannot fork"]
    assert len(provider.requests) == 1


def test_the_request_text_holds_no_absolute_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    provider = FakeRewrites(['s == "-1e-30"'])

    run_rewrites("targets.rewrites.path::negative", {"s": "-1"}, provider)

    text = request_text(provider.requests[0])
    assert "Condition at targets.rewrites.path:3:11: float(s) == -1e-30" in text
    assert str(REPO_ROOT) not in text


def test_an_ask_past_the_token_limit_ends_every_later_ask_unsaid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    limit = Unanswered(Why.LIMIT, "token limit reached", AskCost(1))
    provider = FakeRewrites([limit])

    ran = run_rewrites(TEXT, {"s": "0"}, provider)

    assert llm_said(ran.said) == []
    assert len(provider.requests) == 1


@pytest.fixture
def worked_out(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """Each stop the run's cause analysis was given, counted as ``Loop.causes`` is called."""
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    stops: list[float | None] = []
    causes = loop_module.Loop.causes

    def counted(self: loop_module.Loop, stop_at: float | None) -> tuple[WhyEntry, ...]:
        stops.append(stop_at)
        return causes(self, stop_at)

    monkeypatch.setattr(loop_module.Loop, "causes", counted)
    return stops


def test_no_moment_comes_after_an_ask_met_the_token_limit(
    worked_out: list[float | None],
) -> None:
    provider = FakeRewrites([Unanswered(Why.LIMIT, "token limit reached", AskCost(1))])

    run_rewrites("targets.rewrites.loops::loops", {"s": "0", "n": 0}, provider, LONG)

    assert len(worked_out) == 1


# llm-stuck-moment-needs-a-tool-that-can-ask-token-limit
def test_no_moment_comes_after_the_reply_that_reached_the_token_limit(
    worked_out: list[float | None],
) -> None:
    # the first moment's fourth and last ask reaches the limit
    provider = FakeRewrites(['s == "1e-29"'], limit=4 * sum(TOKENS))

    run_rewrites("targets.rewrites.loops::loops", {"s": "0", "n": 0}, provider, LONG)

    assert len(provider.requests) == 4
    assert len(worked_out) == 1


def test_a_child_pyct_cannot_start_is_said_as_the_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_: object) -> object:
        raise InputStartError("no memory")

    monkeypatch.setattr(rewrites_module, "run_model", refused)
    rewrite = rewrite_code("n > 0", ("n",), "<rewrite m:1:1>")
    assert isinstance(rewrite, Rewrite)

    ran = _Child(time.monotonic() + 1, Building()).run(rewrite.code, {"n": 0})

    assert ran == "cannot start a child: no memory"


def test_the_place_names_the_module_by_its_dotted_name() -> None:
    target = loaded(TEXT)
    helper = sys.modules[json.__name__]

    assert target.module_of(target.file) == "targets.rewrites.text"
    assert target.module_of(str(helper.__file__)) == "json"
    assert target.module_of("/nowhere/lost.py") == "lost"


def kept_at_line_2() -> tuple[Rewrites, Site]:
    """The tool for COUNTED with `s == "1e-30"` kept for line 2's true side."""
    target = loaded(COUNTED)
    tool = Rewrites(FakeRewrites([]), target, Told(Scope.of_module(target.file), Tell()))
    site = Site(target.file, 2, 7)
    rewrite = rewrite_code('s == "1e-30"', ("s", "n"), "<rewrite counted:2:7>")
    assert isinstance(rewrite, Rewrite)
    tool.kept.keep(Condition(site, True), rewrite)
    return tool, site


def test_a_kept_rewrite_whose_ask_gives_no_input_leaves_the_plan_s_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    tool, site = kept_at_line_2()
    forks = (Branch(["==", ["float", "s"], 1e-30], True, site), Branch([">", "n", 0], True, site))
    wanted = plan(forks)
    assert wanted is not None
    held: list[object] = []

    def answered(wanted: object, origin: object, limit: float, asked: object = None) -> Solved:
        held.append(asked)
        answer = Unsat() if asked is not None else Sat({"s": "1e-30", "n": 1})
        return Solved(answer, 0.0, Ask(0, wanted.aim, 0, ()))  # type: ignore[attr-defined]

    monkeypatch.setattr(rewrites_module, "solver_answer", answered)
    monkeypatch.setattr(loop_module, "solver_answer", answered)

    solved = tool.solved(wanted, Seed.of({"s": "1e-30", "n": 0}), 5.0)

    assert isinstance(solved.answer, Sat)
    assert solved.source.value == "solver"
    assert held[0] is not None and held[1] is None


def test_a_kept_rewrite_whose_ask_used_the_limit_keeps_the_plan_for_a_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    tool, site = kept_at_line_2()
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, site),))
    assert wanted is not None

    def slow(wanted: object, origin: object, limit: float, asked: object = None) -> Solved:
        time.sleep(limit)
        return Solved(Unsat(), limit, Ask(0, wanted.aim, 0, ()))  # type: ignore[attr-defined]

    monkeypatch.setattr(rewrites_module, "solver_answer", slow)

    solved = tool.solved(wanted, Seed.of({"s": "0", "n": 0}), 0.2)

    assert isinstance(solved.answer, Timeout)
    # the pick ran out of time at the condition, so rewrites may ask about it at a moment
    assert list(tool.given_up) == [Condition(site, True)]


def test_a_pick_a_kept_rewrite_ran_out_on_is_answered_in_the_solver_s_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    tool, site = kept_at_line_2()
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, site),))
    assert wanted is not None

    def slow(wanted: object, origin: object, limit: float, asked: object = None) -> Solved:
        time.sleep(limit)
        return Solved(Unsat(), limit, Ask(0, wanted.aim, 0, ()))  # type: ignore[attr-defined]

    monkeypatch.setattr(rewrites_module, "solver_answer", slow)

    solved = tool.solved(wanted, Seed.of({"s": "0", "n": 0}), 0.2)

    assert isinstance(solved.answer, Timeout)
    assert solved.in_place is True


def test_the_plan_s_own_timeout_after_a_kept_rewrite_is_the_solver_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    tool, site = kept_at_line_2()
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, site),))
    assert wanted is not None
    held: list[object] = []

    def answered(wanted: object, origin: object, limit: float, asked: object = None) -> Solved:
        held.append(asked)
        answer = Unsat() if asked is not None else Timeout()
        return Solved(answer, 0.0, Ask(0, wanted.aim, 0, ()))  # type: ignore[attr-defined]

    monkeypatch.setattr(rewrites_module, "solver_answer", answered)
    monkeypatch.setattr(loop_module, "solver_answer", answered)

    solved = tool.solved(wanted, Seed.of({"s": "0", "n": 0}), 5.0)

    assert held[0] is not None and held[1] is None
    assert isinstance(solved.answer, Timeout)
    assert solved.in_place is False


def test_the_ask_with_a_kept_rewrite_gets_what_its_child_left_of_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    tool, site = kept_at_line_2()
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, site),))
    assert wanted is not None
    child = _Child.run
    limits: list[float] = []

    def slow_child(self: _Child, *args: object) -> object:
        time.sleep(0.3)
        return child(self, *args)  # pyrefly: ignore[bad-argument-type]

    def answered(wanted: object, origin: object, limit: float, asked: object = None) -> Solved:
        limits.append(limit)
        return Solved(Unsat(), 0.0, Ask(0, wanted.aim, 0, ()))  # type: ignore[attr-defined]

    monkeypatch.setattr(_Child, "run", slow_child)
    monkeypatch.setattr(rewrites_module, "solver_answer", answered)
    monkeypatch.setattr(loop_module, "solver_answer", answered)

    tool.solved(wanted, Seed.of({"s": "0", "n": 0}), 1.0)

    assert limits[0] <= 0.7
    assert limits[1] <= limits[0]


def test_an_entry_with_no_plan_kept_for_its_condition_is_skipped() -> None:
    tool, site = kept_at_line_2()
    entry = WhyEntry(site.file, (3,), Reason.NOT_TAKEN, condition=Condition(site, False))
    going = types.SimpleNamespace(stopped=None, bounds=types.SimpleNamespace(until=None))

    handled = tool.take((entry,), Moment(1, (entry,), run=going))  # pyrefly: ignore[bad-argument-type]

    assert handled == Handled((Outcome.SKIPPED,), asked=False)


def test_a_condition_with_no_argument_a_rewrite_may_read_is_given_up_unasked() -> None:
    target = loaded(COUNTED)
    provider = FakeRewrites(['s == "1e-30"'])
    tool = Rewrites(provider, target, Told(Scope.of_module(target.file), Tell()))
    site = Site(target.file, 2, 7)
    wanted = plan((Branch(["==", ["float", "s"], 1e-30], False, site),))
    assert wanted is not None
    order = {"__class__": "m::Order"}
    origin = Seed.of({"s": [order], "n": {"k": order}})
    tool.given_up[Condition(site, True)] = GivenUp(
        Condition(site, True), wanted, origin, MissWhy.TIMEOUT
    )
    entry = WhyEntry(site.file, (3,), Reason.NOT_TAKEN, condition=Condition(site, True))
    going = types.SimpleNamespace(stopped=None, bounds=types.SimpleNamespace(until=None))

    handled = tool.take((entry,), Moment(1, (entry,), run=going))  # pyrefly: ignore[bad-argument-type]

    assert handled == Handled((Outcome.GAVE_UP,), asked=False)
    assert provider.requests == []


def test_a_try_s_ask_past_the_budget_is_not_asked() -> None:
    spent = types.SimpleNamespace(
        bounds=types.SimpleNamespace(until=time.monotonic() - 1, solver_timeout=5.0)
    )
    file = loaded(TEXT).file
    told = Told(Scope.of_module(file), Tell())
    solves: list[tuple[Answer, float]] = []
    around = _Around(spent, told, Building(), solves)  # pyrefly: ignore[bad-argument-type]
    site = Site(file, 2, 7)
    wanted = plan((Branch([">", "n", 0], False, site),))
    assert wanted is not None
    given = GivenUp(Condition(site, True), wanted, Seed.of({"n": 0}), MissWhy.TIMEOUT)

    assert around.ask(wanted.asked, given) is None
    assert solves == []


# llm-rewrite-no-fork-no-input-ran-the-condition
def test_a_no_fork_line_no_input_ran_is_given_up_said() -> None:
    target = loaded(COUNTED)
    notes: list[Note] = []
    provider = FakeRewrites(['s == "1e-30"'])
    tool = Rewrites(provider, target, Told(Scope.of_module(target.file), Tell(noted=notes.append)))
    site = Site(target.file, 2, 7)
    entry = WhyEntry(site.file, (3,), Reason.NO_FORK, condition=Condition(site, True), sources=())
    # the run's one input ran line 1 alone, not the condition's line
    ran = InputRecord({"s": "0", "n": 0}, (), frozenset({1}))
    going = types.SimpleNamespace(
        stopped=None, bounds=types.SimpleNamespace(until=None), records=[ran]
    )

    handled = tool.take((entry,), Moment(1, (entry,), run=going))  # pyrefly: ignore[bad-argument-type]

    assert handled == Handled((Outcome.GAVE_UP,), asked=False)
    assert notes == [RewriteGivenUp(site, "no input ran the condition")]
    assert provider.requests == []


@dataclass
class Impossible:
    """The tool for COUNTED, with a plan the solver ran out on kept for each side of line 2, whose
    model answers ``impossible`` to each ask."""

    provider: FakeRewrites
    notes: list[Note]
    tool: Rewrites
    site: Site
    moments: int = 0

    def entry(self, side: bool, reason: Reason = Reason.NOT_TAKEN) -> WhyEntry:
        return WhyEntry(self.site.file, (3,), reason, condition=Condition(self.site, side))

    def take(self, *entries: WhyEntry) -> Handled:
        """What the tool does with ``entries`` at the next moment."""
        self.moments += 1
        going = types.SimpleNamespace(
            stopped=None, bounds=types.SimpleNamespace(until=None), pause=lambda seconds: None
        )
        return self.tool.take(entries, Moment(self.moments, entries, run=going))  # pyrefly: ignore[bad-argument-type]


@pytest.fixture
def impossible(monkeypatch: pytest.MonkeyPatch) -> Impossible:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    target = loaded(COUNTED)
    notes: list[Note] = []
    provider = FakeRewrites(["impossible"])
    tool = Rewrites(provider, target, Told(Scope.of_module(target.file), Tell(noted=notes.append)))
    site = Site(target.file, 2, 7)
    for side in (True, False):
        wanted = plan((Branch(["==", ["float", "s"], 1e-30], not side, site),))
        condition = Condition(site, side)
        origin = Seed.of({"s": "0", "n": 0})
        tool.given_up[condition] = GivenUp(condition, wanted, origin, MissWhy.TIMEOUT)
    return Impossible(provider, notes, tool, site)


def test_a_condition_called_impossible_is_not_asked_about_again_and_its_other_side_is(
    impossible: Impossible,
) -> None:
    true, false = impossible.entry(True), impossible.entry(False)

    first = impossible.take(true)
    # the condition's own no fork entry shares its site and side
    alone = impossible.take(true, impossible.entry(True, Reason.NO_FORK))
    beside = impossible.take(true, false)

    assert first == Handled((Outcome.IMPOSSIBLE,), asked=True)
    assert alone == Handled((Outcome.IMPOSSIBLE,) * 2, asked=False)
    assert beside == Handled((Outcome.IMPOSSIBLE,) * 2, asked=True)
    assert [request.condition.side for request in impossible.provider.requests] == [True, False]
    assert impossible.notes == [RewriteImpossible(impossible.site)] * 2


def test_a_reply_of_impossible_that_reaches_the_token_limit_records_both(
    impossible: Impossible,
) -> None:
    impossible.provider.limit = sum(TOKENS)
    true, false = impossible.entry(True), impossible.entry(False)

    first = impossible.take(true, false)
    second = impossible.take(true, false)

    assert impossible.tool.can_ask is False
    assert first == Handled((Outcome.IMPOSSIBLE, Outcome.SKIPPED), asked=True)
    assert second == Handled((Outcome.IMPOSSIBLE, Outcome.SKIPPED), asked=False)


def test_the_solver_s_own_input_still_takes_a_side_called_impossible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    # line 5's true side is unsat until an input takes 9 passes of the loop, since x % 8 is at
    # most 7; the run is stuck before that, after 5 inputs that cover no new line
    code = (
        "def reached(x, n):\n    count = 0\n    while count < n:\n        count += 1\n"
        "    if x % 8 + count == 16:\n        return 1\n    return 0\n"
    )
    (tmp_path / "late_side.py").write_text(code)
    monkeypatch.syspath_prepend(str(tmp_path))
    provider = FakeRewrites(["impossible"])

    ran = run_rewrites("late_side::reached", {"x": 0, "n": 0}, provider, LONG)

    [request] = provider.requests
    assert (request.place, request.answer) == ("late_side:5:7", "unsat")
    [said] = [at for at, line in enumerate(ran.said) if line.startswith("llm: ")]
    [taken] = [at for at, record in enumerate(ran.records, 1) if 6 in record.covered_lines]
    assert ran.said.index(f"input {taken}") > said
    assert ran.records[taken - 1].source is Source.SOLVER


def test_a_number_form_reply_builds_a_str_where_the_seed_holds_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)
    code = "def given(value):\n    if value is None:\n        return 0\n    return 1\n"
    (tmp_path / "none_seed.py").write_text(code)
    monkeypatch.syspath_prepend(str(tmp_path))
    provider = FakeRewrites(["n: int\nn > 3\nvalue = str(n)"])

    ran = run_rewrites("none_seed::given", {"value": None}, provider)

    [built] = [record for record in ran.records if 4 in record.covered_lines]
    assert built.source is Source.SUMMARY
    assert type(built.args["value"]) is str
