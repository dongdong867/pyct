"""Acceptance tests for the summarize-a-lost-call story through ``pyct run``, as versions of the
called function took formulas' place: ``--llm rewrites`` switches the tool on, alone or in
``all``, the token limit ends the asks for versions, and a recorded run replays its asks.

Each run's base URLs point at a stub on localhost or at a local port nothing listens on, and
neither real key reaches pyct, so no request leaves the machine.
"""

from pathlib import Path

from tests.acceptance.harness import summary_line
from tests.acceptance.llm_stub import (
    Stub,
    closed_port,
    llm_lines,
    llm_run,
    read_recording,
    recordings,
)
from tests.acceptance.lost_calls import BOTH, POW, SHIFTED

SEED = '{"n": 3}'


# llm-switch-per-tool-summaries-alone
def test_llm_rewrites_switches_on_versions_alone(stub: Stub, tmp_path: Path) -> None:
    result = llm_run(stub.port, tmp_path, SEED, "--llm", "rewrites", target=SHIFTED)

    assert result.returncode == 0, result.stderr
    assert llm_lines(result.stderr)[0].endswith("tools: rewrites")
    assert not any("Suggest seeds" in str(each.body) for each in stub.received)
    assert any("Write a Python version of" in str(each.body) for each in stub.received)


# llm-switch-per-tool-all-holds-summaries
def test_llm_all_holds_summaries_after_seeds_and_before_rewrites(
    stub: Stub, tmp_path: Path
) -> None:
    result = llm_run(stub.port, tmp_path, SEED, "--llm", "all", target=SHIFTED)

    assert result.returncode == 0, result.stderr
    assert (
        llm_lines(result.stderr)[0] == "llm: openai:gpt-6-luna, tools: seeds, summaries, rewrites"
    )


# llm-switch-per-tool, the ignored reply
def test_a_version_reply_with_no_code_block_says_rewrites_reply_ignored(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a stub whose reply to the version ask holds no code block
    stub.reply = "I cannot write one."

    # When pyct runs `shifted` with `--llm rewrites`
    result = llm_run(stub.port, tmp_path, SEED, "--llm", "rewrites", target=SHIFTED)

    # Then stderr says the rewrites reply was ignored for having no code block
    assert result.returncode == 0, result.stderr
    assert "llm: rewrites reply ignored: no code block" in llm_lines(result.stderr)


def asked_functions(stub: Stub) -> list[str]:
    """The function each version ask the stub got asks a version of, read from its text."""
    texts = [str(each.body) for each in stub.received]
    return [text.split("Write a Python version of ")[1].split(":")[0] for text in texts]


# llm-summary-for-a-call-pyct-cannot-follow-stops-at-the-token-limit
def test_the_asks_for_versions_end_at_the_token_limit(stub: Stub, tmp_path: Path) -> None:
    # `both` loses `n` at `bin`, then at int's `__pow__`; the first reply reaches the limit
    stub.reply = POW

    result = llm_run(
        stub.port, tmp_path, SEED, "--llm", "rewrites", "--llm-limit", "150", target=BOTH
    )

    assert result.returncode == 0, result.stderr
    assert asked_functions(stub) == ["builtins.bin"]
    assert "llm: token limit reached; no more asks" in llm_lines(result.stderr)
    assert summary_line(result.stdout)["stopped"] == "no fork to flip"


# llm-summary-for-a-call-pyct-cannot-follow-wait-not-counted, as the summary's `llm` entry counts it
def test_the_llm_entry_counts_the_wait_for_a_loss_site_s_reply(stub: Stub, tmp_path: Path) -> None:
    stub.reply = POW
    stub.delay = 2.0

    result = llm_run(stub.port, tmp_path, SEED, "--llm", "rewrites", target=SHIFTED)

    assert result.returncode == 0, result.stderr
    assert len(stub.received) == 1
    llm = summary_line(result.stdout)["llm"]
    assert isinstance(llm, dict)
    assert llm["asks"] == 1
    assert 2.0 <= llm["seconds"] < 30.0  # pyrefly: ignore[unsupported-operation]


def summary_said(stderr: str) -> list[str]:
    return [line for line in llm_lines(stderr) if line.startswith("llm: version of")]


# llm-summary-for-a-call-pyct-cannot-follow-replayed
def test_a_recorded_ask_about_a_loss_site_is_answered_from_the_file(
    stub: Stub, tmp_path: Path
) -> None:
    stub.reply = POW
    recorded = llm_run(stub.port, tmp_path, SEED, "--llm", "rewrites", target=SHIFTED)
    assert recorded.returncode == 0, recorded.stderr
    [recording] = recordings(tmp_path)
    [_, reply] = read_recording(recording)
    assert (reply["tool"], reply["place"], reply["try"]) == ("rewrites", "builtins.int.__pow__", 1)
    replay = ("--llm", "rewrites", "--llm-replay", str(recording))

    replayed = llm_run(closed_port(), tmp_path, SEED, *replay, target=SHIFTED)

    assert replayed.returncode == 0, replayed.stderr
    assert len(stub.received) == 1
    llm = summary_line(replayed.stdout)["llm"]
    assert isinstance(llm, dict)
    assert (llm["asks"], llm["replayed"], llm["skipped"]) == (0, 1, 0)
    said = summary_said(recorded.stderr)
    assert len(said) == 2
    assert summary_said(replayed.stderr) == said
