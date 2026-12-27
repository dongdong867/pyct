"""The runs a summaries request holds back: those whose values going in are one run's, the latest
whose answer no run with other values going in has, so that a version that writes down the calls
shown fails on them, and the count of runs the request did not show. Each run is of a call
``g(s, answer)``, whose ``answer`` goes in 0 and comes out the count of z in ``s``."""

from pathlib import Path

import pytest

from pyct.core.foundation.branch import Callee, Changed, GoingIn, LossKind, LossRun, Site
from pyct.results.llm_asks import AskCost
from pyct.run.notes import Note, VersionChecked, VersionRefused
from pyct.run.summaries import SummaryReply
from pyct.run.summary_runs import not_shown, shown_runs
from pyct.run.version_checks import AskedRun, CompleteRun
from tests.unit.run.test_summaries import (
    Fake,
    Run,
    one_thread,  # noqa: F401
    record,
    turned,
)

VERSION = 'def g(s, answer):\n    return answer + s.count("z")\n'
# a lookup of the calls "ab" and "a" show that leaves `answer` as it came in for any other `s`
FALLS_THROUGH = 'def g(s, answer):\n    if s == "a":\n        answer = 0\n    return answer\n'
# the call on "ab" written down, and 9 for any other `s`
LOOKUP = 'def g(s, answer):\n    answer = 9 - (s == "ab") * 9\n    return answer\n'


def counted(s: str, answer: int | None = None) -> AskedRun:
    going_in = (GoingIn("arg1", f'"{s}"', True), GoingIn("arg2", "0", False))
    count = s.count("z") if answer is None else answer
    return AskedRun(going_in, (Changed("answer", str(count)),))


def runs_of(*values: str) -> tuple[CompleteRun, ...]:
    """One run on each of the values, from input 1 on."""
    return tuple(CompleteRun(at, counted(s)) for at, s in enumerate(values, start=1))


@pytest.fixture
def site(tmp_path: Path) -> Site:
    """The site of ``g(s, answer)`` in a module of its own."""
    module = tmp_path / "m.py"
    module.write_text("def f(s, answer):\n    return g(s, answer)\n")
    return Site(str(module), 2, 11)


def asked(fake: Fake, site: Site, *values: str) -> list[Note]:
    """The notes of the function's one ask, with one input that ran it on each of the values."""
    runs = [
        LossRun(
            site,
            "g",
            LossKind.CALL,
            (GoingIn("arg1", f'"{s}"', True), GoingIn("arg2", "0", False)),
            (Changed("answer", str(s.count("z"))),),
            Callee("m", "g"),
        )
        for s in values
    ]
    _, notes = turned(fake, Run([record(each) for each in runs]))
    return notes


def test_the_runs_with_the_latest_run_s_values_going_in_are_held_back() -> None:
    runs = runs_of("zz", "a", "zz", "b", "zz")

    assert shown_runs(runs) == (counted("a"), counted("b"))
    assert not_shown(runs, shown_runs(runs)) == 3


def test_runs_whose_values_going_in_are_all_the_same_are_all_shown() -> None:
    runs = runs_of("zz", "zz")

    assert shown_runs(runs) == (counted("zz"), counted("zz"))
    assert not_shown(runs, shown_runs(runs)) == 0


def test_one_run_is_shown() -> None:
    runs = runs_of("ab")

    assert shown_runs(runs) == (counted("ab"),)
    assert not_shown(runs, shown_runs(runs)) == 0


def test_a_run_with_the_same_values_going_in_but_another_answer_is_held_back() -> None:
    runs = (
        CompleteRun(1, counted("a")),
        CompleteRun(2, counted("b", 7)),
        CompleteRun(3, counted("b")),
    )

    assert shown_runs(runs) == (counted("a"),)


def test_past_ten_runs_the_count_holds_each_run_no_shown_run_has_the_values_of() -> None:
    runs = runs_of(*(str(at) for at in range(1, 14)))

    shown = shown_runs(runs)

    assert shown == tuple(counted(str(at)) for at in range(1, 11))
    assert not_shown(runs, shown) == 3


def test_a_version_that_writes_down_the_calls_shown_fails_on_a_run_held_back(site: Site) -> None:
    fake = Fake(SummaryReply(LOOKUP, AskCost(1)))

    notes = asked(fake, site, "ab", "zz")

    [request] = fake.requests
    assert request.calls == ("g('ab', 0) -> 0",)
    assert VersionRefused("m.g", "g('zz', 0) was 2, the version gave 9") in notes


def test_the_checked_note_counts_the_runs_the_request_did_not_show(site: Site) -> None:
    fake = Fake(SummaryReply(VERSION, AskCost(1)))

    notes = asked(fake, site, "ab", "zz")

    assert VersionChecked("m.g", 2, 1) in notes


def test_the_latest_run_whose_answer_no_other_run_has_is_held_back() -> None:
    runs = runs_of("ab", "z", "a")

    assert shown_runs(runs) == (counted("ab"), counted("a"))


def test_the_latest_run_is_held_back_when_each_run_s_answer_is_another_s_too() -> None:
    runs = runs_of("ab", "a")

    assert shown_runs(runs) == (counted("ab"),)


def test_a_lookup_that_falls_through_fails_on_the_run_held_back(site: Site) -> None:
    fake = Fake(SummaryReply(FALLS_THROUGH, AskCost(1)))

    notes = asked(fake, site, "ab", "z", "a")

    [request] = fake.requests
    assert request.calls == ("g('ab', 0) -> 0", "g('a', 0) -> 0")
    assert VersionRefused("m.g", "g('z', 0) was 1, the version gave 0") in notes


def test_runs_that_differ_only_in_a_keyword_name_have_different_values_going_in() -> None:
    by_start, by_stop = (
        CompleteRun(
            number,
            AskedRun(
                (GoingIn("arg1", "1", tracked=True, keyword=keyword),),
                (Changed("answer", "1"),),
            ),
        )
        for number, keyword in enumerate(("start", "stop"), 1)
    )

    assert not_shown((by_start, by_stop), [by_start.run]) == 1
