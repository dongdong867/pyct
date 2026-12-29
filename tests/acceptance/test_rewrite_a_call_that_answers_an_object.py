"""Acceptance tests for a watched call that answered None or an object, which pyct records under
the call's name with ``--llm rewrites``: a run without it is as it was.

Each test spawns ``pyct run``.
"""

import json

import pytest

from tests.acceptance.harness import run_pyct

REGEX = "targets.why.regex::matches"


# record-these-calls-with-their-values-no-rewrites-no-change
@pytest.mark.parametrize("seed", ["x", "ab"])
def test_a_plain_run_of_the_regex_function_is_as_it_was(seed: str) -> None:
    result = run_pyct(REGEX, "--args", json.dumps({"s": seed}))

    assert result.returncode == 0, result.stderr
    first, summary = (json.loads(line) for line in result.stdout.splitlines())
    assert (first["args"], first["forks"]) == ({"s": seed}, [])
    lost = [(each["name"], each["count"], each["line"]) for each in first["downgrades"]]
    assert lost == [("re.match", 1, 5)]
    assert (summary["inputs"], summary["stopped"], summary["llm"]) == (1, "no fork to flip", None)
    [why] = summary["why_uncovered"]
    assert why["reason"] == "no fork"
    assert [each["call"] for each in why["sources"]] == ["re.match"]
