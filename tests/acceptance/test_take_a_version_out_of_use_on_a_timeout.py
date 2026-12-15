"""Acceptance tests for the take-a-version-out-of-use-on-a-timeout story, through ``run()``: at the
first solver timeout on a fork a version made, the version goes out of use for the rest of the
run, said once with the fork's site, its kept entry stays, its function is asked about no more,
and the summary line names its state ``timed out``.

Each run has summaries on with a fake provider, its package intercepted and each input forked,
and the kept versions, when it has any, in a cache folder of the test's own; no test calls a
model. The run's own ask about each fork a test picks answers ``timeout`` at once, as cvc5 does
once its limit runs out, and every other ask goes to the real cvc5.
"""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from pyct.binding.bind import Seed
from pyct.branches.plan import Plan
from pyct.core.entry.in_use import VERSIONS_IN_USE
from pyct.core.foundation.branch import Branch, Fact, Site
from pyct.results.jsonl import render_summary
from pyct.results.llm_asks import LlmUse
from pyct.results.record import InputRecord, MissWhy, Source
from pyct.run import loop as loop_module
from pyct.run.kept_versions import KeptVersions
from pyct.run.loop import Solved
from pyct.run.tell import Ask
from pyct.solver.answer import Answer, Sat, Timeout
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    code_reply,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import (
    BIN,
    BINNED,
    DEEP,
    POW,
    POW_NAME,
    C,
    at,
    places,
)
from tests.acceptance.test_keep_a_version_across_runs import BIN_KEY, kept_entries
from tests.acceptance.test_keep_a_version_across_runs_use import BIN_TEXT, keep
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import LONGER, downgraded

PAIRED = "targets.summaries.calls::paired"
BIN_NAME = "builtins.bin"
# `if t == "0b111":` in `binned`, whose fork reads `bin(n)`'s value
BINNED_IF = 23
# `if k == 5:` in `deep`, whose fork reads the last `pow` call's value
DEEP_IF = 45
# `if len(t) == k + 3:` in `paired`, whose fork reads `bin(n)`'s and `pow(n, 1, 4)`'s values
PAIRED_IF = 181
# a version of int's `__pow__` that forks on the sign of its tracked base at each call site
SIGNED = code_reply(
    "def __pow__(self, other, mod=None):\n"
    "    if mod is None:\n"
    "        return self ** other\n"
    "    if self < 0:\n"
    "        return self ** other % mod\n"
    "    return self ** other % mod"
)
# a version of `bin` that leaves out the sign of a negative number, right on `paired`'s seed
UNSIGNED = code_reply(
    "def bin(x):\n"
    "    if x == 0:\n"
    '        return "0b0"\n'
    '    digits = ""\n'
    "    n = abs(x)\n"
    "    while n > 0:\n"
    "        digits = str(n % 2) + digits\n"
    "        n = n // 2\n"
    '    return "0b" + digits'
)

# what the run's own ask about a fork answers: an answer, or None for the real cvc5's
type Gives = Callable[[Branch], Answer | None]


def answering(monkeypatch: pytest.MonkeyPatch, gives: Gives) -> list[Branch]:
    """The run's own ask about each fork answers what ``gives`` says, a ``timeout`` with its
    whole limit spent. The forks it answered ``timeout`` on, in order."""
    real = loop_module.solver_answer
    timed_out: list[Branch] = []

    def solved(
        wanted: Plan, origin: Seed, limit: float, asked: tuple[Branch | Fact, ...] | None = None
    ) -> Solved:
        fork = wanted.prefix[-1]
        answer = gives(fork) if asked is None else None
        if answer is None:
            return real(wanted, origin, limit, asked)
        if isinstance(answer, Timeout):
            timed_out.append(fork)
        seconds = limit if isinstance(answer, Timeout) else 0.0
        return Solved(answer, seconds, Ask(0, wanted.aim, wanted.path, ()))

    monkeypatch.setattr(loop_module, "solver_answer", solved)
    return timed_out


def at_line(line: int) -> Gives:
    """A ``timeout`` on each fork a version made at ``line``."""
    return lambda fork: Timeout() if fork.summary and fork.site.line == line else None


def on_any_version(fork: Branch) -> Answer | None:
    return Timeout() if fork.summary else None


def timed_out_line(name: str, line: int, col: int) -> str:
    return (
        f"llm: version of {name} not used: the solver timed out on a fork it made at "
        f"{at(line, col)}"
    )


def not_used(done: Summarized) -> list[str]:
    """Each ``not used`` line, in order."""
    return [line for line in done.llm_said() if " not used: " in line]


def after_line(done: Summarized, line: str) -> list[InputRecord]:
    """The inputs that ran after ``line``."""
    said = done.said.index(line)
    before = sum(1 for each in done.said[:said] if each.startswith("input "))
    return done.records[before:]


def run_binned(
    monkeypatch: pytest.MonkeyPatch, provider: FakeSummaries | None = None
) -> Summarized:
    """`binned` run from `{"n": 2}` with a version of `bin`, its fork at `if t == "0b111":`
    timing out."""
    answering(monkeypatch, at_line(BINNED_IF))
    asked = FakeSummaries([BIN]) if provider is None else provider
    return run_summaries(BINNED, {"n": 2}, asked, LONGER)


def listed(done: Summarized) -> list[dict[str, object]]:
    use = LlmUse("openai:gpt-6-luna", ("rewrites",))
    return json.loads(render_summary(done.result, use))["llm"]["rewrites"]


# llm-version-out-of-use-on-timeout, the stderr line with the fork's site
def test_a_timeout_on_a_version_s_fork_says_the_version_is_not_used_with_the_fork_s_site(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `binned` and a version of `bin`, and the solver timing out on `if t == "0b111":`
    # When pyct runs it
    done = run_binned(monkeypatch)

    # Then stderr says the version is not used, with the fork's site
    assert not_used(done) == [timed_out_line(BIN_NAME, BINNED_IF, 7)], done.said


# llm-version-out-of-use-on-timeout, once for each function
def test_a_second_timeout_on_the_version_s_forks_says_nothing_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `binned`, a version of `bin` that forks as it runs, and the solver timing out on
    # every fork the version made
    timed_out = answering(monkeypatch, on_any_version)

    # When pyct runs it
    done = run_summaries(BINNED, {"n": 2}, FakeSummaries([BIN]), LONGER)

    # Then the solver timed out on more than one of the version's forks, and stderr says once
    # that it is not used
    assert len(timed_out) > 1, done.said
    assert len(not_used(done)) == 1, done.said


# llm-version-out-of-use-on-timeout, the real value plain at every call site
def test_later_inputs_get_the_real_value_plain_at_every_call_site(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `deep`, whose four `pow` calls each lose the tracked `n` at int's `__pow__`, a version
    # that forks on the sign of `n` at each call, and the solver timing out on `if k == 5:`
    answering(monkeypatch, at_line(DEEP_IF))

    # When pyct runs it
    done = run_summaries(DEEP, {"n": 3}, FakeSummaries([SIGNED]), LONGER)

    # Then each input after the `not used` line records the downgrade at each of the four sites,
    # and no fork of it names a version
    later = after_line(done, timed_out_line(POW_NAME, DEEP_IF, 7))
    assert later, done.said
    for record in later:
        assert sorted(downgraded(record, "__pow__")) == [
            at(36, 8),
            at(37, 8),
            at(38, 8),
            at(40, 11),
        ], record
        assert not any(fork.versions for fork in record.forks), record


# llm-version-out-of-use-on-timeout, the cache entry stays
def test_the_kept_version_stays_after_a_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given `binned`, a version of `bin` that passes its checks, so it is kept, and the solver
    # timing out on `if t == "0b111":`
    provider = FakeSummaries([BIN], versions=KeptVersions())

    # When pyct runs it, and the version goes out of use
    done = run_binned(monkeypatch, provider)
    assert not_used(done) == [timed_out_line(BIN_NAME, BINNED_IF, 7)], done.said

    # Then the version is still kept
    assert kept_entries(tmp_path) == [{"key": BIN_KEY, "version": BIN_TEXT}]


# llm-version-out-of-use-on-timeout, the next run uses it from the cache
def test_the_next_run_uses_the_kept_version_from_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a run of `binned` whose kept version of `bin` went out of use on a timeout
    first = run_binned(monkeypatch, FakeSummaries([BIN], versions=KeptVersions()))
    assert not_used(first) == [timed_out_line(BIN_NAME, BINNED_IF, 7)], first.said

    # When pyct runs `binned` again
    provider = FakeSummaries([BIN], versions=KeptVersions())
    done = run_summaries(BINNED, {"n": 2}, provider, LONGER)

    # Then no ask is sent, and the kept version is checked from the cache
    assert provider.requests == []
    assert "llm: version of builtins.bin: from the cache, checked on 1 past runs" in done.said
    assert [entry["from"] for entry in listed(done)] == ["cache"]


# llm-version-out-of-use-on-timeout, no new ask
def test_no_new_ask_is_sent_for_the_function(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given `binned`, a version of `bin`, and the solver timing out on every fork it made
    answering(monkeypatch, on_any_version)
    provider = FakeSummaries([BIN])

    # When pyct runs it, and the version goes out of use
    done = run_summaries(BINNED, {"n": 2}, provider, LONGER)
    assert len(not_used(done)) == 1, done.said

    # Then the one ask about `bin` is the one before it came into use
    assert places(provider) == [BIN_NAME]


# llm-version-shown, the state `timed out`
def test_the_summary_line_says_timed_out(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given `binned`, a version of `bin`, and the solver timing out on `if t == "0b111":`
    # When pyct runs it
    done = run_binned(monkeypatch)

    # Then the summary line's entry for `bin` says `timed out`
    assert [entry["state"] for entry in listed(done)] == ["timed out"]


# llm-version-shown, `checked_on`, `version` and `from` keep their values
def test_a_timed_out_entry_keeps_its_from_checked_on_and_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a version of `bin` kept by an earlier run, `binned`, and the solver timing out on
    # `if t == "0b111":`
    keep(BIN_NAME, BIN_TEXT)

    # When pyct runs it, the kept version checked on 1 past run before it is in use
    done = run_binned(monkeypatch, FakeSummaries([BIN], versions=KeptVersions()))
    assert "llm: version of builtins.bin: from the cache, checked on 1 past runs" in done.said

    # Then the summary line's entry keeps where the version came from, the runs it was checked
    # on and the version
    assert listed(done) == [
        {
            "function": BIN_NAME,
            "sites": [at(22, 8)],
            "state": "timed out",
            "from": "cache",
            "checked_on": 1,
            "version": BIN_TEXT,
        }
    ]


# a fork that reads two versions' values
def test_a_fork_that_reads_two_versions_takes_both_out_of_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `paired`, versions of `bin` and int's `__pow__`, and the solver timing out on
    # `if len(t) == k + 3:`, which reads both
    answering(monkeypatch, at_line(PAIRED_IF))

    # When pyct runs it
    done = run_summaries(PAIRED, {"n": 2}, FakeSummaries([BIN, POW]), LONGER)

    # Then stderr says each is not used, with the fork's site, and both are timed out
    assert not_used(done) == [
        timed_out_line(BIN_NAME, PAIRED_IF, 7),
        timed_out_line(POW_NAME, PAIRED_IF, 7),
    ], done.said
    assert [entry["state"] for entry in listed(done)] == ["timed out", "timed out"]


# inputs before the timeout keep `rewrite`
def test_inputs_before_the_timeout_keep_rewrite(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given `binned`, a version of `bin`, and the solver timing out on `if t == "0b111":` from
    # its second ask there on, so that an input aimed at the version's fork runs first
    asked: list[Branch] = []

    def second(fork: Branch) -> Answer | None:
        if not (fork.summary and fork.site.line == BINNED_IF):
            return None
        asked.append(fork)
        return Timeout() if len(asked) > 1 else None

    answering(monkeypatch, second)

    # When pyct runs it
    done = run_summaries(BINNED, {"n": 2}, FakeSummaries([BIN]), LONGER)

    # Then the inputs before the `not used` line that say `rewrite`, one aimed at a fork,
    # still say it in the run's result and on their stdout lines
    later = after_line(done, timed_out_line(BIN_NAME, BINNED_IF, 7))
    before = len(done.records) - len(later)
    rewrites = [each for each in range(before) if done.records[each].source is Source.REWRITE]
    assert any(done.records[each].aim is not None for each in rewrites), done.said
    for each in rewrites:
        assert done.result.records[each].source is Source.REWRITE
        assert json.loads(done.printed[each][0])["source"] == "rewrite"


# the timed-out fork stays a miss
def test_the_timed_out_fork_stays_a_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given `binned`, a version of `bin`, and the solver timing out on `if t == "0b111":`
    # When pyct runs it, and the version goes out of use
    done = run_binned(monkeypatch)
    assert not_used(done) == [timed_out_line(BIN_NAME, BINNED_IF, 7)], done.said

    # Then the fork is a miss on `timeout`
    site = Site(C, BINNED_IF, 7)
    assert MissWhy.TIMEOUT in [miss.why for miss in done.result.misses if miss.site == site]


# a timeout on a dropped version's fork
def test_a_timeout_on_a_dropped_version_s_fork_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `paired`, a version of `bin` wrong on a negative number and one of int's `__pow__`;
    # an ask about `if len(t) == k + 3:` while `bin`'s version is in use answers `n` = -3, an
    # input that drops it; then the first ask about a fork of the dropped version times out,
    # as does each ask about a fork of int's `__pow__` alone
    dropped_forks: list[Branch] = []

    def gives(fork: Branch) -> Answer | None:
        if BIN_NAME in VERSIONS_IN_USE:
            return Sat({"n": -3}) if fork.site.line == PAIRED_IF else None
        if BIN_NAME not in fork.versions:
            return on_any_version(fork)
        dropped_forks.append(fork)
        return Timeout() if len(dropped_forks) == 1 else None

    timed_out = answering(monkeypatch, gives)

    # When pyct runs it
    done = run_summaries(PAIRED, {"n": 2}, FakeSummaries([UNSIGNED, POW]), LONGER)

    # Then the solver timed out on a fork of the dropped version of `bin`, nothing is said of
    # it and its state stays `dropped`, while the version of int's `__pow__`, still in use, goes
    # out of use on its own fork
    assert timed_out[0] is dropped_forks[0], done.said
    assert [line for line in not_used(done) if BIN_NAME in line] == [], done.said
    assert len([line for line in not_used(done) if POW_NAME in line]) == 1, done.said
    assert [entry["state"] for entry in listed(done)] == ["dropped", "timed out"]


# llm-version-out-of-use-on-timeout, no later input says `rewrite` for a fork of the version
def test_no_later_input_says_rewrite_for_a_fork_of_the_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given `binned`, a version of `bin` that forks as it runs, and the solver timing out on
    # `if t == "0b111":` alone, so it answers the version's other forks
    # When pyct runs it, and the version goes out of use
    done = run_binned(monkeypatch)
    later = after_line(done, timed_out_line(BIN_NAME, BINNED_IF, 7))
    first = len(done.records) - len(later)

    # Then the inputs after the `not used` line include ones aimed at those forks, and none says
    # `rewrite`, in the run's result or on its stdout line
    assert any(record.aim is not None for record in later), done.said
    for each, record in enumerate(later, first):
        assert record.source is not Source.REWRITE, done.said
        assert json.loads(done.printed[each][0])["source"] != "rewrite", done.said
