"""Acceptance tests for the track-a-lost-call-through-a-version story's versions in use through
``run()``: once a called function's version passes its checks it comes into use from the next
input on, the latest input that recorded a call of the function runs again, and in each later
input the call's answer comes out tracked through the version, at every call site of the
function, while the target gets the real value.

Each run has summaries on with a fake provider, its package intercepted and each input forked,
unless a test says where its inputs run; no test calls a model.
"""

import json
from collections.abc import Mapping, Sequence

import pytest

from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.core.foundation.branch import Branch
from pyct.results.jsonl import render_summary
from pyct.results.llm_asks import LlmUse
from pyct.results.record import InputRecord, Source
from pyct.run import isolation
from pyct.run.isolation import Isolation
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import BIN, BINNED, DEEP, POW, SHIFTED, SQUARED, at

# a run that goes on well past its first turn
LONGER = Limits(plateau=Plateau(20))


def versioned(
    spec: str,
    seed: Mapping[str, object] | Sequence[Mapping[str, object]],
    reply: str,
    where: Isolation = Isolation.AUTO,
    provider: FakeSummaries | None = None,
) -> Summarized:
    """``spec`` run from ``seed``, the provider answering ``reply``, past the version's ``checked
    on`` line, each input where ``where`` says."""
    asked = FakeSummaries([reply]) if provider is None else provider
    done = run_summaries(spec, seed, asked, LONGER, where)
    assert after_checked(done), done.said
    return done


def after_checked(done: Summarized) -> list[InputRecord]:
    """The inputs that ran after the version's ``checked on`` line."""
    checked = next(at for at, line in enumerate(done.said) if ": checked on " in line)
    before = sum(1 for line in done.said[:checked] if line.startswith("input "))
    return done.records[before:]


def before_checked(done: Summarized) -> list[InputRecord]:
    after = after_checked(done)
    return done.records[: len(done.records) - len(after)]


def forks_at(record: InputRecord, line: int) -> list[Branch]:
    return [each for each in record.forks if each.site.line == line]


def holds(expression: object, name: str) -> bool:
    """Whether the expression reads ``name`` at any depth."""
    if expression == name:
        return True
    return isinstance(expression, list) and any(holds(each, name) for each in expression)


def n_of(record: InputRecord) -> int:
    n = record.args["n"]
    assert isinstance(n, int)
    return n


def downgraded(record: InputRecord, name: str) -> list[str]:
    """The sites, written ``file:line:col``, at which the input names a downgrade of ``name``."""
    return [
        f"{each.site.file}:{each.site.line}:{each.site.col}"
        for each in record.downgrades
        if each.name == name and each.site is not None
    ]


def state_of(done: Summarized) -> object:
    use = LlmUse("openai:gpt-6-luna", ("summaries",))
    [item] = json.loads(render_summary(done.result, use))["llm"]["summaries"]
    return item["state"]


# llm-version-in-use, tracked through the version
def test_a_later_input_forks_on_the_version_s_term_while_the_target_gets_the_real_value() -> None:
    # Given `shifted`, whose `pow(n, 1, 4)` loses the tracked `n`, and a version of int's `__pow__`
    # When pyct runs it past the version's check
    done = versioned(SHIFTED, {"n": 3}, POW)

    # Then each later input forks on the version's term at `k == 2`, and the input that covers
    # `return "two"` is one whose real `pow(n, 1, 4)` is 2
    for record in after_checked(done):
        [fork] = forks_at(record, 16)
        assert holds(fork.expression, "n"), record
    [two] = [record for record in after_checked(done) if 17 in record.covered_lines]
    assert n_of(two) % 4 == 2


# llm-version-in-use, every site shares it
def test_every_call_site_of_the_function_shares_the_version() -> None:
    # Given `deep`, whose four `pow` calls each lose the tracked `n` at int's `__pow__`
    # When pyct runs it with one version of int's `__pow__`
    done = versioned(DEEP, {"n": 3}, POW)

    # Then the seed records a downgrade at each of the four sites, and no later input records one
    # at any of them, each forking on the version's term at `k == 5`
    [seed] = before_checked(done)
    assert sorted(downgraded(seed, "__pow__")) == [at(36, 8), at(37, 8), at(38, 8), at(40, 11)]
    for record in after_checked(done):
        assert downgraded(record, "__pow__") == [], record
        [fork] = forks_at(record, 45)
        assert holds(fork.expression, "n"), record


# llm-version-in-use, from the next input
def test_the_version_comes_into_use_from_the_next_input() -> None:
    # Given `shifted` and a version of int's `__pow__`
    # When pyct runs it
    done = versioned(SHIFTED, {"n": 3}, POW)

    # Then the inputs before the check record the downgrade, and the first input after it none
    for record in before_checked(done):
        assert downgraded(record, "__pow__") == [at(11, 11)], record
    assert downgraded(after_checked(done)[0], "__pow__") == []


# llm-version-in-use, the latest input runs again
def test_the_latest_input_that_recorded_a_call_runs_again() -> None:
    # Given `squared` and two seeds, each an input that records a call of int's `__pow__`
    # When pyct runs it with a version of int's `__pow__`
    done = versioned(SQUARED, [{"n": 2}, {"n": 4}], POW)

    # Then the first input after the check is the second seed's again, labeled summary, aimed at
    # no fork, and it forks on the version's term
    again = after_checked(done)[0]
    assert (again.args, again.source, again.aim) == ({"n": 4}, Source.SUMMARY, None)
    [fork] = forks_at(again, 30)
    assert holds(fork.expression, "n")


# llm-version-in-use, pyct's own process
def test_inputs_in_pyct_s_own_process_use_no_version_and_say_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `binned`, a version of `bin`, and a process that runs a second thread once pyct asked,
    # for a target pyct cannot hand a fresh interpreter, so each later input runs in pyct's own
    # process
    provider = FakeSummaries([BIN])
    monkeypatch.setattr(isolation, "running", lambda: 2 if provider.requests else 1)
    monkeypatch.setattr(isolation, "_named", lambda target: False)

    # When pyct runs it
    done = versioned(BINNED, {"n": 2}, BIN, provider=provider)

    # Then stderr says once that the version is not used, every later input records the
    # downgrade at `bin(n)`, and the summary line keeps the version checked
    not_used = "llm: version of builtins.bin not used: inputs run in pyct's own process"
    assert done.llm_said().count(not_used) == 1
    for record in after_checked(done):
        assert downgraded(record, "bin") == [at(22, 8)], record
    assert state_of(done) == "checked"


# llm-summary-input
def test_an_input_aimed_at_a_version_s_fork_says_summary() -> None:
    # Given `shifted` and a version of int's `__pow__`
    # When pyct runs it
    done = versioned(SHIFTED, {"n": 3}, POW)

    # Then some input is aimed at a fork the version made, and its stdout line says summary
    aimed = [
        line
        for record, (line, _) in zip(done.records, done.printed, strict=True)
        if record.aim is not None and record.source is Source.SUMMARY
    ]
    assert aimed, done.said
    for line in aimed:
        assert json.loads(line)["source"] == "summary"


# inputs in a fresh interpreter
def test_an_input_in_a_fresh_interpreter_tracks_through_the_version() -> None:
    # Given `shifted`, a version of int's `__pow__`, and each input in a fresh interpreter
    # When pyct runs it
    done = versioned(SHIFTED, {"n": 3}, POW, Isolation.FRESH)

    # Then each input after the check forks on the version's term, with no downgrade at the site
    for record in after_checked(done):
        [fork] = forks_at(record, 16)
        assert holds(fork.expression, "n"), record
        assert downgraded(record, "__pow__") == [], record
