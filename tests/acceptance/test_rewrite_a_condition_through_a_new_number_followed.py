"""Acceptance tests for the rewrite-a-condition-through-a-new-number story: a rewrite that calls
something pyct does not follow fails its try, also when another part of it is followed.

Each runs ``run()`` with a fake ``RewriteProvider`` that answers fixed text.
"""

from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    file_of,
    llm_said,
    one_thread,  # noqa: F401
    run_rewrites,
)

TEXT = "targets.rewrites.text::exponent"
AT = f"llm: rewrite for {file_of('text')}:2:7"


# llm-rewrite-not-followed
def test_a_rewrite_partly_followed_fails_with_the_call_pyct_does_not_follow() -> None:
    provider = FakeRewrites(['s == "1e-30" and math.erf(float(s)) < 1'])

    ran = run_rewrites(TEXT, {"s": "0"}, provider)

    tries = [line for line in llm_said(ran.said) if line.startswith(f"{AT}, try 1")]
    assert tries == [f"{AT}, try 1: pyct does not follow erf"]
