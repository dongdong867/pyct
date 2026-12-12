"""Acceptance tests for the summarize-a-lost-call story through ``run()``, as versions of the
called function took formulas' place: where an ask about a loss is placed, the calls it shows,
and what stderr says of its version.

Each run has summaries on with a fake provider, its package intercepted with the recording of
each loop's runs and each input forked; no test calls a model.
"""

from pyct.llm.summaries import request_text
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import POW, POW_CODE, SHIFTED, SQUARED, place, places


# llm-summary-for-a-call-pyct-cannot-follow-asks-at-a-site-in-another-function
def test_the_ask_s_place_is_the_loss_s_in_the_function_that_holds_it() -> None:
    provider = FakeSummaries([POW])

    run_summaries(SHIFTED, {"n": 3}, provider)

    # `pow(n, 1, 4)` in `_quarter`, which `shifted` calls
    assert places(provider) == [place(11, 11)]


# llm-summary-for-a-call-pyct-cannot-follow-asks-at-a-call-in-the-same-function, where the loss is
# `pow`'s own `__pow__` on the tracked int, recorded inside the call, so the call records none
def test_a_loss_at_a_call_in_the_same_function_is_asked_about_and_checked() -> None:
    provider = FakeSummaries([POW])

    done = run_summaries(SQUARED, {"n": 2}, provider)

    code = "".join(f"\n    {line}" for line in POW_CODE.splitlines())
    read = f"llm: version of builtins.int.__pow__:{code}"
    checked = "llm: version of builtins.int.__pow__: checked on 1 past runs"
    said = done.llm_said()
    assert said.index(read) + 1 == said.index(checked)


# llm-summary-for-a-call-pyct-cannot-follow-request-names-a-c-callee, for the loss inside `pow`
def test_the_ask_about_a_loss_at_pow_shows_its_call_with_every_value() -> None:
    provider = FakeSummaries([POW])

    run_summaries(SQUARED, {"n": 2}, provider)

    [request] = provider.requests
    assert request.place == place(29, 8)
    assert "\nint.__pow__(2, 2, 10) -> 4\n" in request_text(request)
