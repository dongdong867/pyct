"""Acceptance tests for the rewrite-what-the-solver-gives-up-on story: when a run with rewrites is
stuck on a condition whose asks ran out, pyct asks a fake provider for an expression equivalent to
the condition or narrower, solves it alone, and keeps its input when it takes the wanted side on
the real code.

Each runs ``run()`` with a fake ``RewriteProvider`` that answers fixed text; the stderr lines are
the command line's words for the notes the run gave.
"""

import dataclasses
import time

import pytest

from pyct.config.budget import Budget
from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.llm.rewrites import TIGHT, request_text
from pyct.results.llm_asks import AskCost, Unanswered, Why
from pyct.results.record import Source, StopKind
from pyct.run import rewrites as rewrites_module
from tests.acceptance.llm_rewrites import (
    FIXED_SAID,
    FIXED_STANDS,
    SHORT,
    TOKENS,
    FakeRewrites,
    file_of,
    llm_said,
    one_thread,  # noqa: F401
    run_rewrites,
)

TEXT = "targets.rewrites.text::exponent"
F = file_of("text")
WANTED = 's == "1e-30"'


# llm-rewrite-when-the-solver-gives-up-keeps-an-input-that-takes-the-side
def test_a_rewrite_s_input_that_takes_the_side_covers_the_line() -> None:
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites([WANTED, FIXED_STANDS]))

    assert llm_said(ran.said) == [
        f"llm: summary for {F}:2:7: {WANTED}",
        f"llm: summary for {F}:2:7: took the wanted side on the only input it holds for",
        f"llm: summary for {F}:2:7: {FIXED_SAID}",
    ]
    [found] = [record for record in ran.result.records if record.args == {"s": "1e-30"}]
    assert 3 in found.covered_lines


# `big(s)`: `if s.isdigit() and int(s) > 10**30:` on line 2 guards `return 1` on line 3
DIGITS = "targets.rewrites.digits::big"
ONE_VALUE = 's == "1000000000000000000000000000001"'


# llm-rewrite-when-the-solver-gives-up
def test_a_reply_of_one_exact_value_covers_the_digits_line() -> None:
    ran = run_rewrites(DIGITS, {"s": "5"}, FakeRewrites([ONE_VALUE, FIXED_STANDS]))

    at = f"llm: summary for {file_of('digits')}:2:23"
    assert llm_said(ran.said) == [
        f"{at}: {ONE_VALUE}",
        f"{at}: took the wanted side on the only input it holds for",
        f"{at}: {FIXED_SAID}",
    ]
    [line_3] = [record for record in ran.records if 3 in record.covered_lines]
    assert line_3.source is Source.SUMMARY
    assert line_3.args == {"s": "1000000000000000000000000000001"}


# llm-rewrite-when-the-solver-gives-up
def test_the_first_request_asks_for_a_rewrite_never_wider_than_the_condition() -> None:
    provider = FakeRewrites([ONE_VALUE])

    run_rewrites(DIGITS, {"s": "5"}, provider)

    text = request_text(provider.requests[0])
    assert TIGHT in text
    assert "never wider than the condition" in text
    assert "widest" not in text
    assert "concrete" not in text


def sentence_with(text: str, words: str) -> str:
    """The request's sentence that holds ``words``."""
    [found] = [each for each in text.split(". ") if words in each]
    return found


# llm-rewrite-when-the-solver-gives-up
def test_the_first_request_names_operations_the_solver_answers_quickly_on() -> None:
    provider = FakeRewrites([ONE_VALUE])

    run_rewrites(DIGITS, {"s": "5"}, provider)

    quick = sentence_with(request_text(provider.requests[0]), "answers quickly on")
    for name in ("`len(s)`", "`s[0]`", "`isdigit()`", "`int(s[0])`"):
        assert name in quick


# llm-rewrite-when-the-solver-gives-up
def test_the_first_request_names_operations_the_solver_often_cannot_answer_on() -> None:
    provider = FakeRewrites([ONE_VALUE])

    run_rewrites(DIGITS, {"s": "5"}, provider)

    slow = sentence_with(request_text(provider.requests[0]), "often cannot answer on")
    for name in ("`count`", "`lstrip`", "`int()`", "`float()`"):
        assert name in slow


# llm-rewrite-when-the-solver-gives-up-sends-the-condition-and-its-path
def test_the_request_holds_the_condition_its_path_the_code_the_input_and_the_answer() -> None:
    provider = FakeRewrites(['s == "-1e-30"'])

    run_rewrites("targets.rewrites.path::negative", {"s": "-1"}, provider)

    request = provider.requests[0]
    assert (request.condition.text, request.condition.side) == ("float(s) == -1e-30", True)
    assert [(each.text, each.side) for each in request.earlier] == [('s.startswith("-")', True)]
    assert 'def negative(s):\n    if s.startswith("-"):' in request.code
    assert request.args == (("s", '"-1"'),)
    assert request.answer in ("unknown", "timeout")
    assert request.place == "targets.rewrites.path:3:11"


# llm-rewrite-when-the-solver-gives-up-asks-about-a-condition-that-is-unsat
def test_a_condition_whose_flip_is_unsat_is_asked_about_and_each_failed_try_says_why() -> None:
    provider = FakeRewrites(["x < 0 and x > 0"])

    ran = run_rewrites("targets.rewrites.never::never", {"x": 1}, provider)

    assert provider.requests[0].answer == "unsat"
    assert "could not answer" not in request_text(provider.requests[0])
    at = f"llm: summary for {file_of('never')}:3:11"
    assert f"{at}, try 1: the solver answered unsat" in llm_said(ran.said)
    assert 4 in ran.result.coverage.uncovered[file_of("never")]


# llm-rewrite-no-fork-lost-value-with-summaries-off
def test_a_line_under_a_condition_with_no_fork_is_not_asked_about() -> None:
    provider = FakeRewrites(["n % 2 == 1"])

    ran = run_rewrites("targets.rewrites.odd::odd", {"n": 0}, provider)

    assert 3 in ran.result.coverage.uncovered[file_of("odd")]
    assert provider.requests == []


# llm-rewrite-when-the-solver-gives-up-waits-until-stuck
def test_a_run_whose_inputs_cover_every_line_never_asks() -> None:
    provider = FakeRewrites(["x > 0"])

    ran = run_rewrites("targets.rewrites.plain::sign", {"x": 0}, provider)

    assert not ran.result.coverage.uncovered[file_of("plain")]
    assert provider.requests == []


# llm-rewrite-when-the-solver-gives-up-asks-once-a-moment
def test_a_condition_missed_at_two_moments_is_asked_about_at_each() -> None:
    provider = FakeRewrites(['s == "1e-29"'])
    # each input adds a pass of the loop and covers no new line, so the run is stuck after 5,
    # and again after 5 more, and stops on the plateau soon after
    limits = Limits(budget=Budget(60), plateau=Plateau(20), solver_timeout=SHORT.solver_timeout)

    ran = run_rewrites("targets.rewrites.loops::loops", {"s": "0", "n": 0}, provider, limits)

    tries = [line for line in llm_said(ran.said) if ", try " in line]
    numbers = [int(line.split(", try ")[1].partition(":")[0]) for line in tries]
    assert numbers[:8] == [1, 2, 3, 4, 5, 6, 7, 8]
    first, second = ran.said.index(tries[3]), ran.said.index(tries[4])
    # the second moment comes after inputs the loop ran between the two
    assert any(line.startswith("input ") for line in ran.said[first:second])


# llm-rewrite-when-the-solver-gives-up-pauses-the-budget-while-waiting
@pytest.mark.serial
def test_the_budget_clock_pauses_while_the_provider_answers() -> None:
    # the one reply spends the token limit, so no second ask waits
    provider = FakeRewrites([WANTED], delay=12.0, limit=sum(TOKENS))
    limits = Limits(budget=Budget(10), solver_timeout=SHORT.solver_timeout)

    ran = run_rewrites(TEXT, {"s": "0"}, provider, limits)

    assert ran.result.stopped.kind is not StopKind.BUDGET
    assert any(3 in record.covered_lines for record in ran.records)


# llm-rewrite-when-the-solver-gives-up-asks-nothing-past-the-budget
def test_a_run_whose_budget_is_spent_when_it_would_be_stuck_asks_nothing() -> None:
    provider = FakeRewrites([WANTED])
    limits = Limits(budget=Budget(1))

    ran = run_rewrites(TEXT, {"s": "0"}, provider, limits)

    assert ran.result.stopped.kind is StopKind.BUDGET
    assert provider.requests == []


# llm-rewrite-when-the-solver-gives-up-asks-nothing-past-the-budget
def test_a_budget_spent_between_two_tries_ends_the_tries_unasked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paused = rewrites_module._Around.pause

    def spent_after(around: rewrites_module._Around, seconds: float) -> None:
        # the first ask's wait is paused as usual, then the budget runs out before the next ask
        paused(around, seconds)
        run = around.run
        run.bounds = dataclasses.replace(run.bounds, until=time.monotonic() - 0.001)  # type: ignore[attr-defined]

    monkeypatch.setattr(rewrites_module._Around, "pause", spent_after)
    provider = FakeRewrites(["I cannot rewrite it."])
    limits = Limits(budget=Budget(60), solver_timeout=SHORT.solver_timeout)

    ran = run_rewrites(TEXT, {"s": "0"}, provider, limits)

    assert len(provider.requests) == 1
    assert ran.result.stopped.kind is StopKind.BUDGET


# llm-rewrite-when-the-solver-gives-up-goes-on-after-a-failed-ask
def test_a_failed_ask_is_skipped_and_the_run_goes_on() -> None:
    failed = Unanswered(Why.PROVIDER, "provider error (HTTP 500)", AskCost(1))
    provider = FakeRewrites([failed])

    ran = run_rewrites(TEXT, {"s": "0"}, provider)

    assert llm_said(ran.said) == ["llm: summaries ask skipped: provider error (HTTP 500)"]
    assert ran.result.stopped.kind is StopKind.NO_FORK
    assert len(provider.requests) == 1


# llm-rewrite-input-says-rewrite
def test_the_rewrite_s_input_says_summary_and_aims_at_the_condition() -> None:
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites([WANTED, FIXED_STANDS]))

    [found] = [record for record in ran.records if record.source is Source.SUMMARY]
    assert found.args == {"s": "1e-30"}
    assert found.aim is not None
    assert (found.aim.site.file, found.aim.site.line, found.aim.site.col) == (F, 2, 7)
