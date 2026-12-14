"""Acceptance tests for the track-a-lost-call-through-a-version story's summary line and replay:
the summary line's ``llm.rewrites`` lists each called function an ask was sent for once, with its
sites, its state and its version, and ``--llm-replay`` answers a version ask from a recording by
the function's name.

The state tests run ``run()`` with a fake provider and render the summary line as the CLI does; the
others run ``pyct run`` against a stub on localhost, or a closed port, so no test calls a model.
"""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from pyct.results.jsonl import render_summary
from pyct.results.llm_asks import AskCost, LlmUse, Unanswered, Why
from pyct.run import isolation, model_runs
from pyct.run.summaries import SummaryReply, SummaryRequest
from tests.acceptance.harness import input_lines, summary_line
from tests.acceptance.llm_stub import (
    Stub,
    closed_port,
    llm_lines,
    llm_run,
    read_recording,
    recordings,
    sources,
)
from tests.acceptance.llm_summaries import (
    FakeSummaries,
    Summarized,
    one_thread,  # noqa: F401
    run_summaries,
)
from tests.acceptance.lost_calls import (
    BIN,
    BIN_WRONG,
    BINNED,
    BOUNDED,
    DEEP,
    POW,
    POW_CODE,
    POW_WRONG,
    SHIFTED,
    at,
)
from tests.acceptance.test_track_a_lost_call_through_a_version_drops import SQUARE
from tests.acceptance.test_track_a_lost_call_through_a_version_in_use import versioned

SEED = '{"n": 3}'
POW_NAME = "builtins.int.__pow__"
KEYS = {"function", "sites", "state", "from", "checked_on", "version"}
REWRITES = ("--llm", "rewrites")


def entries(stdout: str) -> list[dict[str, object]]:
    """Each entry of the summary line's ``llm.rewrites``."""
    llm = summary_line(stdout)["llm"]
    assert isinstance(llm, dict)
    return llm["rewrites"]


# llm-version-shown, once per function
def test_the_summary_line_shows_a_function_once_whichever_sites_share_it(
    stub: Stub, tmp_path: Path
) -> None:
    # Given `deep`, whose four `pow` calls each lose the tracked `n` at int's `__pow__`
    stub.reply = POW

    # When pyct runs it with `--llm rewrites`
    result = llm_run(stub.port, tmp_path, SEED, *REWRITES, target=DEEP)

    # Then the summary line lists int's `__pow__` once, with the four sites in code order
    assert result.returncode == 0, result.stderr
    [entry] = entries(result.stdout)
    assert entry["function"] == POW_NAME
    assert entry["sites"] == [at(36, 8), at(37, 8), at(38, 8), at(40, 11)]


# llm-version-shown, one entry per function
def test_the_summary_line_lists_one_entry_per_function_with_its_sites_state_and_version(
    stub: Stub, tmp_path: Path
) -> None:
    # Given `shifted`, whose `pow(n, 1, 4)` loses the tracked `n`, and a version of int's `__pow__`
    stub.reply = POW

    # When pyct runs it with `--llm rewrites`
    result = llm_run(stub.port, tmp_path, SEED, *REWRITES, target=SHIFTED)

    # Then its entry holds the function, its one site, its state, where its version came from,
    # the runs the version was checked on and the version, and no other key
    assert result.returncode == 0, result.stderr
    [entry] = entries(result.stdout)
    assert set(entry) == KEYS
    assert entry == {
        "function": POW_NAME,
        "sites": [at(11, 11)],
        "state": "in use",
        "from": "model",
        "checked_on": 1,
        "version": f"{POW_CODE}\n",
    }


def listed(done: Summarized) -> list[dict[str, object]]:
    use = LlmUse("openai:gpt-6-luna", ("rewrites",))
    return json.loads(render_summary(done.result, use))["llm"]["rewrites"]


def in_use() -> Summarized:
    return versioned(SHIFTED, {"n": 3}, POW)


def checked(monkeypatch: pytest.MonkeyPatch) -> Summarized:
    # a process that runs a second thread once pyct asked, so each later input runs in pyct's own
    # process and the version stays checked
    provider = FakeSummaries([BIN])
    monkeypatch.setattr(isolation, "running", lambda: 2 if provider.requests else 1)
    monkeypatch.setattr(isolation, "_named", lambda target: False)
    return versioned(BINNED, {"n": 2}, BIN, provider=provider)


def dropped() -> Summarized:
    # a version wrong once `n * n` reaches 10
    return versioned(BOUNDED, {"n": 2}, SQUARE)


def failed() -> Summarized:
    return run_summaries(BINNED, {"n": 5}, FakeSummaries([BIN_WRONG]))


def unanswered() -> Summarized:
    asked = Unanswered(Why.TIMED_OUT, "timed out after 30 s", AskCost(1))
    return run_summaries(SHIFTED, {"n": 3}, FakeSummaries([asked]))


def unchecked(monkeypatch: pytest.MonkeyPatch) -> Summarized:
    # a process that runs a second thread once pyct asked, so no child can check the version
    class Thread(FakeSummaries):
        def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered:
            monkeypatch.setattr(model_runs, "running", lambda: 2)
            return super().summarize(request)

    return run_summaries(SHIFTED, {"n": 3}, Thread([POW]))


# llm-version-shown, the states
@pytest.mark.parametrize(
    ("state", "run"),
    [
        ("in use", lambda monkeypatch: in_use()),
        ("checked", checked),
        ("dropped", lambda monkeypatch: dropped()),
        ("failed", lambda monkeypatch: failed()),
        ("unanswered", lambda monkeypatch: unanswered()),
        ("unchecked", unchecked),
    ],
    ids=["in use", "checked", "dropped", "failed", "unanswered", "unchecked"],
)
def test_the_summary_line_names_the_state_of_each_function(
    state: str, run: Callable[[pytest.MonkeyPatch], Summarized], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given a run whose one function ended in the state
    done = run(monkeypatch)

    # When the summary line is written
    [entry] = listed(done)

    # Then the function's entry names the state
    assert entry["state"] == state


# llm-version-shown, the nulls
def test_checked_on_and_version_are_null_when_no_version_passed(stub: Stub, tmp_path: Path) -> None:
    # Given a run whose reply holds no code block, one whose ask got no answer, and one whose
    # version a check refused
    stub.reply = "I cannot write one."
    no_code = llm_run(stub.port, tmp_path, SEED, *REWRITES, target=SHIFTED)
    stub.reply = POW_WRONG
    refused = llm_run(stub.port, tmp_path, SEED, *REWRITES, target=SHIFTED)
    stub.status = 400
    no_answer = llm_run(stub.port, tmp_path, SEED, *REWRITES, target=SHIFTED)

    # When each summary line is read
    [empty] = entries(no_code.stdout)
    [failed] = entries(refused.stdout)
    [unanswered] = entries(no_answer.stdout)

    # Then each entry has neither the runs it was checked on nor a version
    assert [empty["state"], failed["state"], unanswered["state"]] == [
        "failed",
        "failed",
        "unanswered",
    ]
    for entry in (empty, failed, unanswered):
        assert (entry["checked_on"], entry["version"]) == (None, None)


# llm-summary-input, the stdout line
def test_the_stdout_line_of_an_input_the_version_gave_holds_source_rewrite(
    stub: Stub, tmp_path: Path
) -> None:
    # Given `shifted` and a version of int's `__pow__`
    stub.reply = POW

    # When pyct runs it with `--llm rewrites`
    result = llm_run(stub.port, tmp_path, SEED, *REWRITES, target=SHIFTED)

    # Then an input line says `"source": "rewrite"`, the version having given that input
    assert result.returncode == 0, result.stderr
    assert "rewrite" in sources(result.stdout)
    assert any(line["source"] == "rewrite" and line["aim"] for line in input_lines(result.stdout))


# llm-version-replayed, by the function's name
def test_a_replay_answers_the_version_ask_by_the_function_s_name_with_no_key(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a recording of a run that asked for a version of int's `__pow__`
    stub.reply = POW
    recorded = llm_run(stub.port, tmp_path, SEED, *REWRITES, target=SHIFTED)
    assert recorded.returncode == 0, recorded.stderr
    [recording] = recordings(tmp_path)
    [_, reply] = read_recording(recording)
    assert (reply["tool"], reply["place"], reply["try"]) == ("rewrites", POW_NAME, 1)

    # When pyct replays it with no key, against a port nothing listens on
    replay = (*REWRITES, "--llm-replay", str(recording))
    replayed = llm_run(closed_port(), tmp_path, SEED, *replay, key=None, target=SHIFTED)

    # Then no model is asked, the version comes into use, and the summary line lists it as the
    # recorded run did
    assert replayed.returncode == 0, replayed.stderr
    assert len(stub.received) == 1
    llm = summary_line(replayed.stdout)["llm"]
    assert isinstance(llm, dict)
    assert (llm["asks"], llm["replayed"], llm["skipped"]) == (0, 1, 0)
    assert entries(replayed.stdout) == entries(recorded.stdout)
    assert "rewrite" in sources(replayed.stdout)


# llm-switch-per-tool, the version lines
def test_llm_rewrites_alone_prints_version_lines_for_binned(stub: Stub, tmp_path: Path) -> None:
    # Given `binned`, whose `bin(n)` loses the tracked `n`, and a version of `bin`
    stub.reply = BIN

    # When pyct runs it from `{"n": 0}` with `--llm rewrites` alone
    result = llm_run(stub.port, tmp_path, '{"n": 0}', *REWRITES, target=BINNED)

    # Then stderr prints an `llm: version of builtins.bin:` line
    assert result.returncode == 0, result.stderr
    assert any(
        line.startswith("llm: version of builtins.bin:") for line in llm_lines(result.stderr)
    )


# llm-rewrite-switch, no version line
def test_llm_summaries_alone_prints_no_version_line_for_binned(stub: Stub, tmp_path: Path) -> None:
    # Given `binned`, whose `bin(n)` loses the tracked `n`, and a version of `bin`
    stub.reply = BIN

    # When pyct runs it from `{"n": 0}` with `--llm summaries` alone
    result = llm_run(stub.port, tmp_path, '{"n": 0}', "--llm", "summaries", target=BINNED)

    # Then stderr prints no `llm: version of` line, and no request asks for a version
    assert result.returncode == 0, result.stderr
    assert not any(line.startswith("llm: version of") for line in llm_lines(result.stderr))
    assert not any("Write a Python version of" in str(each.body) for each in stub.received)
