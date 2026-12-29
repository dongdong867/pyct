"""Acceptance tests for a watched call that answered None or an object, which pyct records under
the call's name with ``--llm rewrites``, asks a version of and checks: a run without it is as it
was. Using a version that passes is in ``test_use_a_rewrite_at_an_object_call``.

Each test spawns ``pyct run``, those with ``--llm`` with a stub model on localhost.
"""

import json
from pathlib import Path
from typing import cast

import pytest

from tests.acceptance.harness import run_pyct
from tests.acceptance.llm_stub import Received, Stub, llm_lines, llm_run, serving

REGEX = "targets.why.regex::matches"
OBJECTS = "targets.summaries.objects"
# `re.match(r"a+b", s)`: None or an object, by find and slices
MATCHES = """\
```python
def matches(s):
    i = 0
    while i < len(s) and s[i] == "a":
        i += 1
    if i > 0 and s[i:].startswith("b"):
        return True
    return None
```
"""


def said(stderr: str, name: str) -> list[str]:
    """The ``llm: version of`` lines about ``name``, the reply's code lines left out."""
    return [line for line in llm_lines(stderr) if line.startswith(f"llm: version of {name}")]


def request_text(received: Received) -> str:
    """The text of the request the stub got."""
    [message] = cast("list[dict[str, str]]", received.body["input"])
    return message["content"]


def ran(port: int, cache: Path, target: str, args: str, *flags: str) -> str:
    """stderr of a ``--llm rewrites`` run of ``target``."""
    argv = ("--args", args, "--llm", "rewrites", *flags)
    result = llm_run(port, cache, *argv, target=target)
    assert result.returncode == 0, result.stderr
    return result.stderr


# ask-and-check-two-patterns
def test_two_patterns_get_two_asks_each_under_its_own_name(tmp_path: Path) -> None:
    with serving(Stub(MATCHES)) as stub:
        # no version reads the second pattern, so no inputs cover every line
        args = '{"s": "aab", "t": "aab"}'
        stderr = ran(stub.port, tmp_path, f"{OBJECTS}::two_patterns", args, "--budget", "5")

    first, second = "re.match('a+b', _)", "re.match('x+y', _)"
    texts = [request_text(each) for each in stub.received]
    assert len(texts) == 2
    assert f"the call {first}," in texts[0]
    assert f"the call {second}," in texts[1]
    # a fork of the version may later time out the solver, which adds a line
    assert said(stderr, first)[:2] == [
        f"llm: version of {first}:",
        f"llm: version of {first}: checked on 1 past runs",
    ]
    # the one reply is wrong for the other pattern
    assert said(stderr, second)[1:] == [
        f"llm: version of {second} refused: {second} with ('aab') was None, the version gave True"
    ]


# ask-and-check-always-an-object
def test_a_call_that_always_gives_an_object_gets_no_ask(tmp_path: Path) -> None:
    with serving(Stub(MATCHES)) as stub:
        stderr = ran(stub.port, tmp_path, f"{OBJECTS}::always", '{"n": 1}')

    assert stub.received == []
    assert said(stderr, "datetime.timedelta(_)") == [
        "llm: version of datetime.timedelta(_) skipped: no recorded call gave None, and the"
        " calling function does not test the object"
    ]


# ask-and-check-empty-dict-lookup
def test_a_lookup_in_an_empty_dict_gets_no_ask(tmp_path: Path) -> None:
    with serving(Stub(MATCHES)) as stub:
        stderr = ran(stub.port, tmp_path, f"{OBJECTS}::looked_up", '{"s": "q"}')

    assert stub.received == []
    assert said(stderr, "builtins.dict.get") == [
        "llm: version of builtins.dict.get({}, _) skipped: it looks up a key in a plain dict"
    ]


# ask-and-check-a-rewrite-that-never-forks
def test_a_version_that_never_forks_is_refused(tmp_path: Path) -> None:
    with serving(Stub("```python\ndef matches(s):\n    return True\n```")) as stub:
        stderr = ran(stub.port, tmp_path, REGEX, '{"s": "ab"}')

    assert said(stderr, "re.match('a+b', _)")[-1] == (
        "llm: version of re.match('a+b', _) refused: it reads nothing pyct tracks: it forks on"
        " no tracked value in the recorded calls"
    )


# ask-and-check-kept-across-runs
def test_a_checked_version_is_kept_and_serves_the_next_run(tmp_path: Path) -> None:
    name = "re.match('a+b', _)"
    with serving(Stub(MATCHES)) as stub:
        ran(stub.port, tmp_path, REGEX, '{"s": "x"}')
        again = ran(stub.port, tmp_path, REGEX, '{"s": "x"}')

    assert len(stub.received) == 1
    assert said(again, name)[1:] == [
        f"llm: version of {name}: from the cache, checked on 1 past runs"
    ]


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
