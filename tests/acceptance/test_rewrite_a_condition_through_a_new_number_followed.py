"""Acceptance tests for the rewrite-a-condition-through-a-new-number story: a rewrite or a build
that calls something pyct does not follow fails its try, also when another part of it is
followed; a build's input still runs.

Each runs ``run()`` with a fake ``RewriteProvider`` that answers fixed text.
"""

from pyct.results.record import Source
from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    file_of,
    llm_said,
    one_thread,  # noqa: F401
    run_rewrites,
)

TEXT = "targets.rewrites.text::exponent"
AT = f"llm: summary for {file_of('text')}:2:7"
BIG = "targets.rewrites.digits::big"
# line 2 of digits.py holds `int(s) > 10**30` at column 23
BIG_AT = f"llm: summary for {file_of('digits')}:2:23"


# llm-rewrite-not-followed
def test_a_rewrite_partly_followed_fails_with_the_call_pyct_does_not_follow() -> None:
    provider = FakeRewrites(['s == "1e-30" and math.erf(float(s)) < 1'])

    ran = run_rewrites(TEXT, {"s": "0"}, provider)

    tries = [line for line in llm_said(ran.said) if line.startswith(f"{AT}, try 1")]
    assert tries == [f"{AT}, try 1: pyct does not follow erf"]


# llm-rewrite-not-followed
def test_a_build_pyct_does_not_follow_fails_its_try() -> None:
    # Given a reply whose build calls math.erf, which pyct does not follow
    provider = FakeRewrites(["n: int\nn > 10**30\ns = str(math.erf(n))"])

    # When the run asks for the rewrite
    ran = run_rewrites(BIG, {"s": "5"}, provider)

    # Then the try fails with the call's name
    tries = [line for line in llm_said(ran.said) if line.startswith(f"{BIG_AT}, try 1")]
    assert tries == [f"{BIG_AT}, try 1: pyct does not follow erf"]


# llm-rewrite-not-followed
def test_a_build_pyct_does_not_follow_still_runs_its_input() -> None:
    # Given a reply whose build calls math.erf and writes the value it gives, 1, into a 31-digit s
    provider = FakeRewrites(["n: int\nn > 10**30\ns = str(10**30 + int(math.erf(n)))"])

    # When the run asks for the rewrite
    ran = run_rewrites(BIG, {"s": "5"}, provider)

    # Then the input built with the plain value runs, and line 3 it ran stays covered
    [first, *_] = [record for record in ran.records if record.source is Source.SUMMARY]
    assert first.args == {"s": "1000000000000000000000000000001"}
    assert 3 in first.covered_lines
    assert 3 not in ran.result.coverage.uncovered[file_of("digits")]
