"""Acceptance tests for fill-a-left-out-parameter-s-simple-default.

Each test runs a function of ``targets/bools/left_out_flags.py`` through the command line with
a seed that leaves out a parameter with a default.
"""

import json

from tests.acceptance.harness import (
    REPO_ROOT,
    first_line,
    input_lines,
    lines_expressions_and_sides,
    numbers_of,
    run_pyct,
)

MODULE = "targets.bools.left_out_flags"
FILE = str(REPO_ROOT / "targets" / "bools" / "left_out_flags.py")


def args_of(line: dict[str, object]) -> dict[str, object]:
    """The arguments a printed line holds."""
    args = line["args"]
    assert isinstance(args, dict), line
    return args


# left-out-flag-forks
def test_a_left_out_flag_forks_and_the_solver_turns_it_on() -> None:
    result = run_pyct(f"{MODULE}::shout", '{"value": "a"}')

    assert result.returncode == 0, result.stderr
    seeded, *solved = input_lines(result.stdout)
    # as text, so the order of the keys and false, not 0, are part of the check
    assert json.dumps(seeded["args"]) == '{"value": "a", "strict": false}'
    assert lines_expressions_and_sides(seeded) == [(2, "strict", False)]
    assert 3 not in numbers_of(seeded, "covered")[FILE]
    turned_on = [line for line in solved if args_of(line)["strict"] is True]
    assert turned_on, result.stdout
    assert all(line["source"] == "solver" for line in turned_on)
    assert 3 in numbers_of(turned_on[0], "covered")[FILE]


# positional-only-gap
def test_a_positional_only_default_after_a_gap_forks_and_python_fills_the_gap() -> None:
    result = run_pyct(f"{MODULE}::count", '{"a": 1}')

    assert result.returncode == 0, result.stderr
    lines = input_lines(result.stdout)
    assert args_of(lines[0]) == {"a": 1, "c": 0}
    assert lines_expressions_and_sides(lines[0]) == [(8, [">", "c", 5], False)]
    assert any(9 in numbers_of(line, "covered")[FILE] for line in lines[1:]), result.stdout
    assert all("b" not in args_of(line) for line in lines)
    assert [line["failure"] for line in lines] == [None] * len(lines)


# contradicted-default
def test_a_default_its_hint_contradicts_stays_out_so_a_printed_line_runs_again() -> None:
    result = run_pyct(f"{MODULE}::width", '{"n": 1}')

    assert result.returncode == 0, result.stderr
    lines = input_lines(result.stdout)
    assert len(lines) > 1, result.stdout
    assert all(args_of(line).keys() == {"n"} for line in lines), result.stdout

    printed = args_of(lines[1])
    again = run_pyct(f"{MODULE}::width", "--args", json.dumps(printed))

    assert again.returncode == 0, again.stderr
    assert args_of(first_line(again.stdout)) == printed
