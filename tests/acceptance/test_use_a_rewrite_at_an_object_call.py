"""Acceptance tests for a version in use at a call that answered None or an object, under the
call's name: it runs on the tracked values and says only which of the two the call gives, the
call's own answer going to the target.

The ``pyct run`` tests spawn it with a stub model on localhost; the last one runs ``run()`` with
each input in a fresh interpreter.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, override

from pyct.run.isolation import Isolation
from tests.acceptance.llm_stub import Stub, llm_lines, llm_run, serving
from tests.acceptance.llm_summaries import FakeSummaries, one_thread, run_summaries

__all__ = ["one_thread"]

REGEX = "targets.why.regex::matches"
OBJECTS = "targets.summaries.objects"
NAME = "re.match('a+b', _)"


def rewrite(first: str, then: str) -> str:
    """A reply that reads ``re.match(r"FIRST+THEN", s)`` by find and slices."""
    return f"""\
```python
def matches(s):
    i = 0
    while i < len(s) and s[i] == "{first}":
        i += 1
    if i > 0 and s[i:].startswith("{then}"):
        return True
    return None
```
"""


MATCHES = rewrite("a", "b")
# right for the texts its own two forks give, with no loop, so a run's forks come to an end
TWO_STARTS = """\
```python
def matches(s):
    if s.startswith("ab"):
        return True
    if s.startswith("aab"):
        return True
    return None
```
"""
# wrong for a text that starts with `a` and has no `b` after
STARTS_WITH_A = """\
```python
def matches(s):
    if s.startswith("a"):
        return True
    return None
```
"""


@dataclass
class TwoPatterns(Stub):
    """Answers each ask with the version of the pattern the request names."""

    @override
    def answer(self, path: str, body: Mapping[str, object]) -> tuple[int, Mapping[str, object]]:
        asked = str(body["input"])
        self.reply = rewrite("x", "y") if "x+y" in asked else MATCHES
        return super().answer(path, body)


@dataclass(frozen=True)
class Ran:
    """One run: its ``llm:`` and ``why`` lines, each input line and the summary line."""

    llm: list[str]
    why: list[str]
    inputs: list[dict[str, Any]]
    summary: dict[str, Any]

    def lost(self, line: dict[str, Any]) -> list[str]:
        return [each["name"] for each in line["downgrades"]]

    def covered(self, line: dict[str, Any]) -> list[int]:
        [lines] = line["covered"].values()
        return cast("list[int]", lines)


def ran(stub: Stub, cache: Path, target: str, args: str) -> Ran:
    result = llm_run(stub.port, cache, "--args", args, "--llm", "rewrites", target=target)
    assert result.returncode == 0, result.stderr
    *inputs, summary = (json.loads(line) for line in result.stdout.splitlines())
    why = [line for line in result.stderr.splitlines() if line.startswith("why ")]
    return Ran(llm_lines(result.stderr), why, inputs, summary)


# use-it-at-the-call-no-match-to-a-match
def test_from_no_match_the_run_reaches_the_line_of_a_match(tmp_path: Path) -> None:
    with serving(Stub(MATCHES)) as stub:
        done = ran(stub, tmp_path, REGEX, '{"s": "x"}')

    seed, *later = done.inputs
    assert done.lost(seed) == ["re.match"]
    matched = [each for each in later if 8 in done.covered(each)]
    assert matched
    # a None answer is noted as lost as an object answer is
    assert all(done.lost(each) == ["re.match"] for each in later)
    assert done.summary["stopped"] == "every line and branch covered"


# use-it-at-the-call-a-match-to-no-match
def test_from_a_match_the_run_reaches_the_line_of_no_match(tmp_path: Path) -> None:
    with serving(Stub(MATCHES)) as stub:
        done = ran(stub, tmp_path, REGEX, '{"s": "ab"}')

    unmatched = [each for each in done.inputs if 7 in done.covered(each)]
    assert unmatched
    assert all(done.lost(each) == ["re.match"] for each in unmatched)
    assert done.summary["stopped"] == "every line and branch covered"


# use-it-at-the-call-wrong-on-none
def test_a_version_wrong_on_none_is_dropped_and_its_kept_entry_deleted(tmp_path: Path) -> None:
    with serving(Stub(STARTS_WITH_A)) as stub:
        done = ran(stub, tmp_path, REGEX, '{"s": "x"}')

    [dropped] = [line for line in done.llm if " dropped " in line]
    assert dropped.startswith(f"llm: version of {NAME} dropped at input ")
    assert f": {NAME} with ('a" in dropped
    assert dropped.endswith("') was None, the version gave True")
    assert done.lost(done.inputs[-1]) == ["re.match"]
    assert list((tmp_path / "llm" / "versions").iterdir()) == []


# use-it-at-the-call-object-passed-on
def test_the_call_s_own_object_goes_on_to_the_target(tmp_path: Path) -> None:
    with serving(Stub(MATCHES)) as stub:
        done = ran(stub, tmp_path, f"{OBJECTS}::passed_on", '{"s": "x"}')

    # `return held.group()` runs on the real match
    matched = [each for each in done.inputs if 33 in done.covered(each)]
    assert matched
    assert all(done.lost(each) == ["re.match"] for each in matched)
    assert not [line for line in done.llm if " dropped " in line]


# use-it-at-the-call-two-patterns
def test_each_call_uses_the_version_of_its_own_name(tmp_path: Path) -> None:
    with serving(TwoPatterns()) as stub:
        done = ran(stub, tmp_path, f"{OBJECTS}::two_patterns", '{"s": "aab", "t": "aab"}')

    assert len(stub.received) == 2
    assert not [line for line in done.llm if " dropped " in line or " refused" in line]
    assert any(14 in done.covered(each) for each in done.inputs)


# use-it-at-the-call-kept-across-runs
def test_a_kept_version_is_used_in_the_next_run(tmp_path: Path) -> None:
    with serving(Stub(MATCHES)) as stub:
        ran(stub, tmp_path, REGEX, '{"s": "x"}')
        again = ran(stub, tmp_path, REGEX, '{"s": "x"}')

    assert len(stub.received) == 1
    assert f"llm: version of {NAME}: from the cache, checked on 1 past runs" in again.llm
    assert any(8 in again.covered(each) for each in again.inputs)


# use-it-at-the-call-the-missed-line-still-names-the-call
def test_a_line_behind_the_test_of_the_answer_still_names_the_call(tmp_path: Path) -> None:
    # no text of one character matches `a+b`, so line 41 is missed with the version in use
    with serving(Stub(MATCHES)) as stub:
        done = ran(stub, tmp_path, f"{OBJECTS}::one_character", '{"s": "q"}')

    [why] = [line for line in done.why if line.startswith("why 41 in ")]
    assert "never true, no fork; s lost in re.match at " in why


def test_a_call_first_reached_with_the_version_in_use_is_still_named(tmp_path: Path) -> None:
    # line 49 runs `re.match` only once the version is in use, on texts of one character
    with serving(Stub(TWO_STARTS)) as stub:
        done = ran(stub, tmp_path, f"{OBJECTS}::second_site", '{"s": "xx"}')

    assert not [line for line in done.llm if " dropped " in line or " not used" in line]
    assert done.summary["stopped"] == "no fork to flip"
    [why] = [line for line in done.why if line.startswith("why 51 in ")]
    assert "never true, no fork; s lost in re.match at " in why
    assert why.endswith("targets/summaries/objects.py:49:11")


def test_an_input_in_a_fresh_interpreter_uses_the_version(tmp_path: Path) -> None:
    done = run_summaries(REGEX, {"s": "x"}, FakeSummaries([MATCHES]), isolation=Isolation.FRESH)

    matched = [record for record in done.records if 8 in _lines(record.covered_lines)]
    assert matched, done.said
    assert not [line for line in done.said if " dropped " in line or " not used" in line]


def _lines(covered: object) -> set[int]:
    return set(cast("set[int]", covered))
