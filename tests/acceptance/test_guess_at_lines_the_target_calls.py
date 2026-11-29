"""Acceptance tests for the guess-at-lines-the-target-calls story: a stuck moment's missed lines
include those of the functions the target calls in its package, so guesses ask about a
decorator's wrapper line, while the summary line keeps to the target's file.

Each runs ``run()`` on ``targets.guesses.guarded::code``, which ``targets/guesses/guard.py``
wraps, with a fake ``GuessProvider`` that answers fixed guesses; the stderr lines are the command
line's words for the notes the run gave.
"""

from pyct.results.causes import Reason
from pyct.results.record import Source, StopKind
from pyct.run.isolation import Isolation
from tests.acceptance.llm_guesses import (
    FakeGuesses,
    Options,
    Ran,
    file_of,
    line_of,
    one_thread,  # noqa: F401
    run_guesses,
)

GUARDED = "targets.guesses.guarded::code"
G = file_of("guard")
# the wrapper's `except` line, and the line it holds
CAUGHT = line_of("guard", "except (ValueError, TypeError):")
ASKED = f"llm: guesses for {G}:{CAUGHT}, {G}:{CAUGHT + 1} (handler)"
REACHED = f"llm: guess 1 reached {G}:{CAUGHT}, {G}:{CAUGHT + 1}"
# a text argument raises a TypeError into the wrapper's handler
WRONG_TYPE = {"n": "x"}


def _guess_input(ran: Ran) -> str:
    """The stderr place of the guess's input, as ``input N``."""
    [number] = [n for n, record in enumerate(ran.records, 1) if record.source is Source.GUESS]
    return f"input {number}"


# llm-guess-for-a-stuck-line, for a wrapper's handler line
def test_a_wrapper_s_handler_line_gets_a_guess_ask() -> None:
    provider = FakeGuesses([[]])

    ran = run_guesses(GUARDED, {"n": 5}, provider)

    assert ran.guess_lines()[0] == ASKED
    [asked] = provider.requests[0].lines
    assert (asked.module, asked.lines, asked.cause) == (
        "targets.guesses.guard",
        (CAUGHT, CAUGHT + 1),
        "handler",
    )


# llm-guess-for-a-stuck-line, a guess that reaches a wrapper's line
def test_a_guess_that_reaches_the_wrapper_line_says_so() -> None:
    provider = FakeGuesses([[WRONG_TYPE]])

    ran = run_guesses(GUARDED, {"n": 5}, provider)

    assert ran.guess_lines() == [ASKED, REACHED]
    assert ran.said.index(REACHED) == ran.said.index(_guess_input(ran)) + 1


# llm-guess-for-a-stuck-line, with no fork left to flip
def test_no_fork_left_asks_about_the_wrapper_line_before_it_stops() -> None:
    provider = FakeGuesses([[]])
    never = line_of("guarded", 'return "never"')

    ran = run_guesses(GUARDED, {"n": 5}, provider)

    [unsat] = [entry for entry in ran.result.why_uncovered if never in entry.lines]
    assert unsat.reason is Reason.NOT_TAKEN
    assert unsat.tries is not None and unsat.tries.unsat == 1
    assert len(provider.requests) == 1
    assert [each.module for each in provider.requests[0].lines] == ["targets.guesses.guard"]
    assert ASKED in ran.guess_lines()
    assert ran.result.stopped.kind is StopKind.NO_FORK


# llm-guess-for-a-stuck-line, the summary line keeps to the target's file
def test_the_summary_keeps_to_the_target_s_file() -> None:
    provider = FakeGuesses([[]])
    guarded = file_of("guarded")

    ran = run_guesses(GUARDED, {"n": 5}, provider)

    assert ran.guess_lines()[0] == ASKED
    coverage = ran.result.coverage
    assert set(coverage.covered) == set(coverage.total) == set(coverage.uncovered) == {guarded}
    assert {entry.file for entry in ran.result.why_uncovered} == {guarded}


# llm-guess-for-a-stuck-line, an input run in a process of its own
def test_a_wrapper_line_reached_in_an_input_s_own_process() -> None:
    provider = FakeGuesses([[WRONG_TYPE]])

    ran = run_guesses(GUARDED, {"n": 5}, provider, options=Options(isolation=Isolation.FORK))

    assert ran.guess_lines() == [ASKED, REACHED]
    assert ran.said.index(REACHED) == ran.said.index(_guess_input(ran)) + 1


# llm-guess-for-a-stuck-line, the request holds the code of the function a callee line is in
def test_the_request_holds_the_wrapper_s_code() -> None:
    provider = FakeGuesses([[]])

    run_guesses(GUARDED, {"n": 5}, provider)

    code = provider.requests[0].code
    wrapper = (
        "def wrapper(*args: object, **kwargs: object) -> str:\n"
        "    try:\n"
        "        return fn(*args, **kwargs)\n"
        "    except (ValueError, TypeError):\n"
        '        return "refused"'
    )
    assert code.count(wrapper) == 1
    assert "def code(n) -> str:\n    if n > 3 and n < 2:" in code
