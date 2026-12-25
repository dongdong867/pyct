"""Acceptance tests for follow-a-plain-string-repeated-by-a-tracked-count: a plain str times a
tracked int or bool is a tracked str, whose count the solver picks.

Each test spawns ``python -P -m pyct`` through the harness: the repeat is followed only if the
fork on it reaches the solver and the solver's answer, run by plain Python, takes the other side.
The last one's base URLs point at a stub on localhost, so no request leaves the machine.
"""

from pathlib import Path

import pytest

from targets.strs import counted_repeats
from tests.acceptance.harness import REPO_ROOT, input_lines, run_pyct, summary_line
from tests.acceptance.llm_stub import Stub, llm_lines, llm_run
from tests.acceptance.test_fork_on_a_split_s_count_before_it_unpacks import covers, line_of
from tests.acceptance.test_lists import args_of, listed, solved

REPEATS = "targets.strs.counted_repeats"
REPEATS_FILE = str(REPO_ROOT / "targets" / "strs" / "counted_repeats.py")
MANY = "targets.rewrites.letters::many"
MANY_FILE = str(REPO_ROOT / "targets" / "rewrites" / "letters.py")


def reached_from_one(function: str) -> tuple[list[dict[str, object]], int]:
    """The input lines of a run on the function from n = 1, and the n of the one solver input
    that ran its `return 1`. No line lists a downgrade."""
    result = run_pyct(f"{REPEATS}::{function}", '{"n": 1}')
    assert result.returncode == 0, result.stderr
    lines = input_lines(result.stdout)
    assert [line["downgrades"] for line in lines] == [[]] * len(lines)

    one = line_of("return 1", REPEATS_FILE, after=f"def {function}(")
    assert not covers(lines[0], one, REPEATS_FILE)
    (reached,) = [line for line in solved(lines) if covers(line, one, REPEATS_FILE)]
    n = args_of(reached)["n"]
    assert type(n) is int and getattr(counted_repeats, function)(n) == 1
    return lines, n


# follow-a-plain-string-repeated-by-a-tracked-count-length-picks-the-count
def test_a_length_picks_the_count() -> None:
    # Given a fork on len("a" * n) > 5
    # When pyct runs it from n = 1
    _, n = reached_from_one("long_enough")

    # Then the solver's n is the first that is long enough
    assert n == 6


# follow-a-plain-string-repeated-by-a-tracked-count-count-on-either-side
@pytest.mark.parametrize(
    ("function", "repeat"),
    [
        ("count_on_the_left", ["*", "n", "'ab'"]),
        ("count_on_the_right", ["*", "'ab'", "n"]),
    ],
)
def test_a_count_on_either_side_is_picked_and_written_there(
    function: str, repeat: list[object]
) -> None:
    # Given a fork that compares the repeat with "ababab"
    # When pyct runs it from n = 1
    lines, n = reached_from_one(function)

    # Then the solver's n makes the three copies, and the fork holds the order the target wrote
    assert n == 3
    [(_, expression, taken)] = listed(lines[0])
    assert (expression, taken) == (["==", repeat, "'ababab'"], False)


# follow-a-plain-string-repeated-by-a-tracked-count-no-copies
def test_a_count_of_zero_or_less_gives_no_copies() -> None:
    # Given a fork on "a" * n == ""
    # When pyct runs it from n = 1
    _, n = reached_from_one("no_copies")

    # Then the solver's n is any that Python makes no copies for
    assert n <= 0


# follow-a-plain-string-repeated-by-a-tracked-count-bool-count
def test_a_bool_count_is_picked_through_its_condition() -> None:
    # Given a fork on "yes" * (n > 9) == "yes"
    # When pyct runs it from n = 1
    _, n = reached_from_one("by_a_bool")

    # Then the solver's n makes the bool True
    assert n > 9


# follow-a-plain-string-repeated-by-a-tracked-count-long-joined-length
def test_a_long_joined_length_is_reached_with_one_answer() -> None:
    # Given a fork on the length of a repeat joined to a plain str, far past the seed's
    # When pyct runs it
    result = run_pyct(f"{REPEATS}::long_address", '{"n": 1}')

    # Then one sat answer reaches the line, and no ask runs to its time limit
    assert result.returncode == 0, result.stderr
    (line,) = solved(input_lines(result.stdout))
    at = line_of("return 1", REPEATS_FILE, after="def long_address(")
    assert covers(line, at, REPEATS_FILE)
    counts = {"sat": 1, "unsat": 0, "unknown": 0, "timeout": 0}
    assert summary_line(result.stdout)["solver"] == counts


# follow-a-plain-string-repeated-by-a-tracked-count-length-picks-the-count
def test_a_count_read_from_a_list_of_strs_and_ints_is_picked_and_the_run_goes_on() -> None:
    # Given a count read from the end of a list that holds a str too, and a later fork on k
    # When pyct runs it
    result = run_pyct(f"{REPEATS}::count_from_a_list", '{"row": ["a", 1], "k": 0}')

    # Then a solver input's last item makes the three copies
    assert result.returncode == 0, result.stderr
    lines = solved(input_lines(result.stdout))
    after = "def count_from_a_list("
    two = line_of("return 2", REPEATS_FILE, after=after)
    (copied,) = [line for line in lines if covers(line, two, REPEATS_FILE)]
    row = args_of(copied)["row"]
    assert isinstance(row, list) and row[-1] == 3

    # and another takes the later fork
    one = line_of("return 1", REPEATS_FILE, after=after)
    assert any(covers(line, one, REPEATS_FILE) for line in lines)


# follow-a-plain-string-repeated-by-a-tracked-count-build-in-a-summary-keeps-its-term
def test_a_build_in_a_summary_keeps_its_term_on_the_number(stub: Stub, tmp_path: Path) -> None:
    # Given a number-form reply whose build repeats a plain str by the number, for a condition
    # the solver runs to its limit on
    stub.reply = 'n: int\nn > 64\nvalue = "a" * n + "@x"'

    # When pyct runs the target with summaries on
    limit = ("--solver-timeout", "1")
    result = llm_run(
        stub.port, tmp_path, '{"value": "a"}', "--llm", "summaries", *limit, target=MANY
    )

    # Then the first built input takes the wanted side, and its fork reads the value as its term
    # on n: a build that lost the count gives a plain str, which the fork reads as `value`
    assert result.returncode == 0, result.stderr
    [first, *_] = [line for line in input_lines(result.stdout) if line["source"] == "summary"]
    value = args_of(first)["value"]
    assert isinstance(value, str) and value == "a" * (len(value) - 2) + "@x"
    built = ["+", ["*", "'a'", "n"], "'@x'"]
    assert listed(first) == [(2, [">", ["count", built, "'a'"], 64], True)]

    # and no try fails, as one whose build records a fork does
    at = f"llm: summary for {MANY_FILE}:2:7"
    assert [line for line in llm_lines(result.stderr) if line.startswith(at)] == [
        f'{at}: n > 64, with value = "a" * n + "@x"',
        f"{at}: took the wanted side on 4 inputs",
    ]
