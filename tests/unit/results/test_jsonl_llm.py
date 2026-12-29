"""The summary line's ``llm`` entry: what the run's LLM tools asked, replayed, skipped, spent and
waited, and each called function a version was asked for, or null for a run with no ``--llm``."""

import dataclasses
import json

from pyct.core.foundation.branch import Site
from pyct.results.coverage import Coverage
from pyct.results.jsonl import render_summary
from pyct.results.llm_asks import KeptAnswers, LlmUse, SummaryState, VersionSummary
from pyct.results.record import InputRecord, RunResult, Stop, StopKind
from tests.unit.environment import ENVIRONMENT

RESULT = RunResult(
    entry="m::f",
    records=(InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset({1})),),
    coverage=Coverage(covered={"m.py": frozenset({1})}, lines={"m.py": frozenset({1})}),
    stopped=Stop(kind=StopKind.NO_FORK),
    environment=ENVIRONMENT,
)


def test_a_run_with_no_llm_writes_null() -> None:
    assert json.loads(render_summary(RESULT))["llm"] is None


# llm-tokens-reported-summary-and-stderr
def test_the_entry_names_the_model_the_tools_and_the_counts() -> None:
    use = LlmUse(
        "openai:gpt-6-luna", ("seeds",), asks=1, tokens_in=1200, tokens_out=300, seconds=12.3
    )

    payload = json.loads(render_summary(RESULT, use))

    assert payload["llm"] == {
        "model": "openai:gpt-6-luna",
        "tools": ["seeds"],
        "asks": 1,
        "replayed": 0,
        "skipped": 0,
        "tokens": {"in": 1200, "out": 300},
        "seconds": 12.3,
        "rewrites": [],
        "summaries": {"symbolic": 0, "fixed": 0},
    }


def test_the_entry_counts_the_symbolic_and_the_fixed_summaries_apart() -> None:
    result = dataclasses.replace(RESULT, kept_answers=KeptAnswers(symbolic=2, fixed=1))

    payload = json.loads(render_summary(result, LlmUse("openai:gpt-6-luna", ("summaries",))))

    assert payload["llm"]["summaries"] == {"symbolic": 2, "fixed": 1}
    # a run with no --llm writes null all the same
    assert json.loads(render_summary(result))["llm"] is None


def test_the_entry_writes_its_seconds_to_the_millisecond() -> None:
    use = LlmUse("openai:gpt-6-luna", ("seeds",), seconds=0.12345)

    assert json.loads(render_summary(RESULT, use))["llm"]["seconds"] == 0.123


def written(
    function: str, sites: list[str], state: str, checked_on: int | None, version: str | None
) -> dict[str, object]:
    """One function's entry as the summary line writes it, for a version the model gave."""
    return {
        "function": function,
        "sites": sites,
        "state": state,
        "from": "model",
        "checked_on": checked_on,
        "version": version,
    }


# llm-version-shown
def test_the_entry_lists_each_function_summaries_asked_about_once_with_its_sites_and_state() -> (
    None
):
    version = "def bin(x):\n    return str(x)\n"
    pow_sites = (Site("m.py", 3, 4), Site("m.py", 8, 4))
    pow_ = VersionSummary("builtins.int.__pow__", pow_sites, SummaryState.CHECKED, 5, version)
    failed = VersionSummary("builtins.bin", (Site("m.py", 9, 8),), SummaryState.FAILED, None, None)
    unanswered = VersionSummary("m.f", (Site("n.py", 20, 4),), SummaryState.UNANSWERED, None, None)
    unchecked = VersionSummary("m.g", (Site("n.py", 30, 4),), SummaryState.UNCHECKED, None, version)
    result = dataclasses.replace(RESULT, summaries=(pow_, failed, unanswered, unchecked))

    payload = json.loads(render_summary(result, LlmUse("openai:gpt-6-luna", ("rewrites",))))

    assert payload["llm"]["rewrites"] == [
        written("builtins.int.__pow__", ["m.py:3:4", "m.py:8:4"], "checked", 5, version),
        written("builtins.bin", ["m.py:9:8"], "failed", None, None),
        written("m.f", ["n.py:20:4"], "unanswered", None, None),
        written("m.g", ["n.py:30:4"], "unchecked", None, version),
    ]
