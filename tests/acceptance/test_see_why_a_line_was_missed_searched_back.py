"""Acceptance tests for see-why-a-line-was-missed by searching back from the line: the cause
is a side no input took, as the sides each input recorded say."""

from tests.acceptance.harness import run_pyct
from tests.acceptance.test_see_why_a_line_was_missed_paths import cause, entry_for, spec


def test_the_line_after_an_or_names_the_part_no_input_took_when_another_crashed_in_its_body() -> (
    None
):
    target, file = spec("or_body", "or_body")

    result = run_pyct(target, '{"raw": "1"}')

    assert result.returncode == 0, result.stderr
    # one input took `cached` and returned, another took `force` and crashed in the body
    assert cause(entry_for(result.stdout, 12)) == {
        "reason": "no fork",
        "condition": {"file": file, "line": 9, "col": 21, "side": False},
        "sources": [],
    }
