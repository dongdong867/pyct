"""Acceptance tests for follow-a-plain-string-repeated-by-a-tracked-count: a plain str times a
tracked int is a tracked str, whose count the solver picks.

Each test spawns ``python -P -m pyct`` through the harness: the repeat is followed only if the
fork on it reaches the solver and the solver's answer, run by plain Python, takes the other side.
"""

from targets.strs import counted_repeats
from tests.acceptance.harness import REPO_ROOT, input_lines, run_pyct, summary_line
from tests.acceptance.test_fork_on_a_split_s_count_before_it_unpacks import line_of
from tests.acceptance.test_lists import args_of, solved

REPEATS = "targets.strs.counted_repeats"
REPEATS_FILE = str(REPO_ROOT / "targets" / "strs" / "counted_repeats.py")


# follow-a-plain-string-repeated-by-a-tracked-count-long-joined-length
def test_a_long_joined_length_is_reached_with_one_answer() -> None:
    # Given a fork on the length of a repeat joined to a plain str, far past the seed's
    # When pyct runs it
    result = run_pyct(f"{REPEATS}::long_address", '{"n": 1}')

    # Then one sat answer reaches the line, and no ask runs to its time limit
    assert result.returncode == 0, result.stderr
    (line,) = solved(input_lines(result.stdout))
    n = args_of(line)["n"]
    assert isinstance(n, int) and counted_repeats.long_address(n) == 1
    covered = line["covered"]
    assert isinstance(covered, dict)
    at = line_of("return 1", REPEATS_FILE, after="def long_address(")
    assert at in covered[REPEATS_FILE]
    assert summary_line(result.stdout)["solver"] == {
        "sat": 1,
        "unsat": 0,
        "unknown": 0,
        "timeout": 0,
    }
