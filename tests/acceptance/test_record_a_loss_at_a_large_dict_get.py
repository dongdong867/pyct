"""Acceptance tests for the record-a-loss-at-a-large-dict-get ticket: a tracked key into a plain
dict's `get` past 300 keys records a run of its loss, which stderr names, and no model is asked,
since the dict cannot be written. One ``pyct run`` against a stub on localhost serves every test,
so no test calls a model."""

from subprocess import CompletedProcess

import pytest

from tests.acceptance.llm_stub import Stub, llm_lines, llm_run, serving

# `LARGE.get(s)` reads a plain dict of 301 keys
PAST_LIMIT = "targets.dicts.plain_lookups::past_limit"


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> tuple[CompletedProcess[str], Stub]:
    """`past_limit` run once with the seed ``k0`` and summaries, its model the stub."""
    cache = tmp_path_factory.mktemp("cache")
    with serving(Stub()) as stub:
        result = llm_run(stub.port, cache, '{"s": "k0"}', "--llm", "summaries", target=PAST_LIMIT)
    return result, stub


# llm-version-asked
def test_a_large_dict_s_get_says_why_no_version_is_asked(
    ran: tuple[CompletedProcess[str], Stub],
) -> None:
    # Given past_limit and the seed "k0", which the large dict holds
    # When pyct runs it with summaries
    result, _ = ran

    # Then stderr says dict.get's version is skipped, as its runs keep no values
    assert result.returncode == 0, result.stderr
    assert "llm: version of builtins.dict.get skipped: no recorded run" in llm_lines(result.stderr)


# llm-version-asked
def test_a_large_dict_s_get_sends_no_ask(ran: tuple[CompletedProcess[str], Stub]) -> None:
    # Given past_limit and the seed "k0"
    # When pyct runs it with summaries
    result, stub = ran

    # Then the stub got no request
    assert result.returncode == 0, result.stderr
    assert stub.received == []
