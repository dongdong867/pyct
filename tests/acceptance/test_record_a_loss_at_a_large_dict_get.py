"""Acceptance tests for the record-a-loss-at-a-large-dict-get ticket: a tracked key into a plain
dict's `get` or bracket read past 300 keys records a run of its loss, which stderr names, and no
model is asked, since the dict cannot be written; a tracked index into a plain list past 300 items
records a run that can be written, and a model is asked. Each run is against a stub on localhost,
so no test calls a model."""

from pathlib import Path
from subprocess import CompletedProcess

import pytest

from tests.acceptance.llm_stub import Received, Stub, llm_lines, llm_run, serving

# `LARGE.get(s)` reads a plain dict of 301 keys
PAST_LIMIT = "targets.dicts.plain_lookups::past_limit"
# `LARGE[s]` reads the same dict
PAST_LIMIT_READ = "targets.dicts.plain_lookups::past_limit_read"
# `NUMS[n]` reads a plain list of the 301 ints 0 to 300
LIST_PAST_LIMIT = "targets.lists.plain_lookups::past_limit"
LIST_GETITEM_VERSION = "```python\ndef __getitem__(self, index):\n    return self[index]\n```"

# a run of the list's past_limit and the requests its stub got
ListRead = tuple[CompletedProcess[str], list[Received]]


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


# run-plain-lookup-past-limit
def test_a_large_dict_s_bracket_read_says_why_no_version_is_asked(tmp_path: Path) -> None:
    # Given past_limit_read and the seed "k0", which the large dict holds
    # When pyct runs it with summaries, its model a stub
    with serving(Stub()) as stub:
        result = llm_run(
            stub.port, tmp_path, '{"s": "k0"}', "--llm", "summaries", target=PAST_LIMIT_READ
        )

    # Then stderr says dict.__getitem__'s version is skipped, as its runs keep no values, and the
    # stub got no request
    assert result.returncode == 0, result.stderr
    skipped = "llm: version of builtins.dict.__getitem__ skipped: no recorded run"
    assert skipped in llm_lines(result.stderr)
    assert stub.received == []


@pytest.fixture(scope="module")
def list_read(tmp_path_factory: pytest.TempPathFactory) -> ListRead:
    """A run of the list's past_limit from the seed 0 with summaries, its stub replying with a
    version of list.__getitem__."""
    with serving(Stub(reply=LIST_GETITEM_VERSION)) as stub:
        result = llm_run(
            stub.port,
            tmp_path_factory.mktemp("list_read"),
            '{"n": 0}',
            "--llm",
            "summaries",
            target=LIST_PAST_LIMIT,
        )
    return result, stub.received


# run-plain-lookup-past-limit
def test_a_long_list_s_read_sends_one_ask(list_read: ListRead) -> None:
    # Given a run of past_limit, whose NUMS[n] reads a list of 301 small ints, from n = 0
    result, received = list_read

    # Then the stub got one request, which names list.__getitem__
    assert result.returncode == 0, result.stderr
    [request] = received
    assert "builtins.list.__getitem__" in str(request.body)


# run-plain-lookup-past-limit
def test_a_long_list_s_read_says_a_version_line(list_read: ListRead) -> None:
    # Given the same run
    result, _ = list_read

    # Then stderr says a version of list.__getitem__
    assert result.returncode == 0, result.stderr
    said = llm_lines(result.stderr)
    assert any(line.startswith("llm: version of builtins.list.__getitem__") for line in said)
