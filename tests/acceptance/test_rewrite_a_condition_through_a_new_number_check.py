"""Acceptance tests for the rewrite-a-condition-through-a-new-number story: a rewrite of a condition
with a fork is kept only after the solver's further inputs for it, each run on the real code, take
the wanted side, and stderr says how that check ended.

Each runs ``run()`` with a fake ``RewriteProvider`` that answers fixed text.
"""

from pyct.results.record import InputRecord, Source
from tests.acceptance.llm_rewrites import (
    FIXED_SAID,
    FakeRewrites,
    file_of,
    llm_said,
    one_thread,  # noqa: F401
    run_rewrites,
)

TEXT = "targets.rewrites.text::exponent"
F = file_of("text")
AT = f"llm: summary for {F}:2:7"
# five strings that `float(s) == 1e-30` each holds for
FIVE = 's == "1e-30" or s == "1E-30" or s == "1e-030" or s == "1.0e-30" or s == "10e-31"'


def rewrite_inputs(records: list[InputRecord]) -> list[InputRecord]:
    return [record for record in records if record.source is Source.SUMMARY]


# llm-rewrite-kept
def test_a_rewrite_that_holds_for_more_inputs_is_kept_after_its_check() -> None:
    # Given a rewrite that five strings meet, each taking the wanted side
    # When the run is stuck on line 2 and the rewrite is asked for
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites([FIVE]))

    # Then the rewrite is kept, said only after its check's last input ran, and no try failed
    numbers = [at + 1 for at, record in enumerate(ran.records) if record.source is Source.SUMMARY]
    last_checked = ran.said.index(f"input {numbers[3]}")
    [kept] = [at for at, line in enumerate(ran.said) if line.startswith(f"{AT}: took the wanted")]
    assert kept > last_checked
    assert not any(line.startswith(f"{AT}, try ") for line in llm_said(ran.said))


# llm-rewrite-kept
def test_the_check_runs_three_more_inputs_each_new() -> None:
    # Given a rewrite that five strings meet
    provider = FakeRewrites([FIVE])

    # When the run asks for it once
    ran = run_rewrites(TEXT, {"s": "0"}, provider)

    # Then its first input and 3 more, each a new string, run on the real code
    found = rewrite_inputs(ran.records)
    assert len(found) == 4
    assert len({record.args["s"] for record in found}) == 4
    assert all(3 in record.covered_lines for record in found)
    assert len(provider.requests) == 1


# llm-rewrite-check-said
def test_a_rewrite_checked_on_three_more_inputs_says_four() -> None:
    # Given a rewrite that five strings meet
    # When its check runs 3 more inputs that each take the wanted side
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites([FIVE]))

    # Then stderr says it took the wanted side on 4 inputs
    assert llm_said(ran.said)[-1] == f"{AT}: took the wanted side on 4 inputs"


# llm-rewrite-kept
def test_each_check_input_is_a_rewrite_input() -> None:
    # Given a rewrite that two strings meet
    # When its check runs the second
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites(['s == "1e-30" or s == "1E-30"']))

    # Then both inputs say rewrite, and line 3 they ran stays covered
    found = rewrite_inputs(ran.records)
    assert sorted(record.args["s"] for record in found) == ["1E-30", "1e-30"]
    assert all(3 in record.covered_lines for record in found)
    assert 3 not in ran.result.coverage.uncovered[F]


# llm-rewrite-check-said
def test_a_rewrite_that_holds_for_two_inputs_says_all_two() -> None:
    # Given a rewrite that two strings meet
    # When the solver finds no third input for it
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites(['s == "1e-30" or s == "1E-30"']))

    # Then stderr says it took the wanted side on all 2 inputs it holds for
    assert llm_said(ran.said)[-1] == f"{AT}: took the wanted side on all 2 inputs it holds for"


# llm-rewrite-check-said
def test_a_rewrite_of_one_value_says_the_only_input() -> None:
    # Given a rewrite that one string meets
    # When the solver finds no second input for it
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites(['s == "1e-30"']))

    # Then stderr says it took the wanted side on the only input it holds for, and that the
    # condition ended on it
    assert llm_said(ran.said)[-2:] == [
        f"{AT}: took the wanted side on the only input it holds for",
        f"{AT}: {FIXED_SAID}",
    ]
