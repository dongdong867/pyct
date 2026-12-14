"""Acceptance tests for the record-a-loss-at-a-large-dict-get ticket: a tracked key into a plain
dict's `get` past 300 keys records a run of its loss, which stderr names, and no model is asked,
since the dict cannot be written. Each run is against a stub on localhost, so no test calls a
model."""

from pathlib import Path

from tests.acceptance.llm_stub import Stub, llm_lines, llm_run, serving

# `LARGE.get(s)` reads a plain dict of 301 keys
PAST_LIMIT = "targets.dicts.plain_lookups::past_limit"


# llm-version-asked
def test_a_large_dict_s_get_says_why_no_version_is_asked(tmp_path: Path) -> None:
    # Given past_limit and the seed "k0", which the large dict holds
    # When pyct runs it with summaries, its model a stub
    with serving(Stub()) as stub:
        result = llm_run(
            stub.port, tmp_path, '{"s": "k0"}', "--llm", "summaries", target=PAST_LIMIT
        )

    # Then stderr says dict.get's version is skipped, as its runs keep no values, and the stub
    # got no request
    assert result.returncode == 0, result.stderr
    assert "llm: version of builtins.dict.get skipped: no recorded run" in llm_lines(result.stderr)
    assert stub.received == []
