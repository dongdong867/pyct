"""Acceptance tests for reject-a-number-answer-whose-input-cannot-change: a number answer whose
every number builds one input is not kept, and the next request says why; one whose condition
allows one number is kept as before.

Each spawns ``pyct run`` with ``--llm summaries`` and its base URLs at a stub on localhost, so no
request leaves the machine; each build runs in a child forked from pyct's process.
"""

import json
from pathlib import Path

from tests.acceptance.harness import REPO_ROOT, input_lines
from tests.acceptance.llm_rewrites import FIXED_SAID, FIXED_STANDS
from tests.acceptance.llm_stub import Stub, llm_lines, llm_run

REWRITES = REPO_ROOT / "targets" / "rewrites"
MANY_AT = f"llm: summary for {REWRITES / 'letters.py'}:2:7"
EXPONENT_AT = f"llm: summary for {REWRITES / 'text.py'}:2:7"
SAME_INPUT = "every number builds the same input"


def said(stderr: str, at: str) -> list[str]:
    """The ``llm:`` lines about one condition."""
    return [line for line in llm_lines(stderr) if line.startswith(at)]


def test_an_answer_that_builds_one_input_is_refused_and_the_next_request_says_why(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a reply whose every number builds the same 65 letters
    stub.reply = 'n: int\nn > 0\nvalue = "a" * (65 + n * 0) + "@x"'

    # When pyct runs the target with summaries on. The target's own ask spends the solver's
    # 10 s, and the ask for another input takes 1 s of processor time at each try
    flags = ("--llm", "summaries", "--budget", "none")
    target = "targets.rewrites.letters::many"
    result = llm_run(stub.port, tmp_path, '{"value": "a"}', *flags, target=target, timeout=180)

    # Then the first try fails with the reason, and nothing is kept
    assert result.returncode == 0, result.stderr
    lines = said(result.stderr, MANY_AT)
    assert f"{MANY_AT}, try 1: {SAME_INPUT}" in lines
    assert not any("took the wanted side" in line for line in lines)

    # and the second request, not the first, carries the reason
    first, second, *_ = [json.dumps(received.body) for received in stub.received]
    assert SAME_INPUT not in first
    assert SAME_INPUT in second

    # and each try ran its one input once
    built = [line["args"] for line in input_lines(result.stdout) if line["source"] == "summary"]
    assert built == [{"value": "a" * 65 + "@x"}] * len(stub.received)


def test_an_answer_whose_condition_allows_one_number_is_kept(stub: Stub, tmp_path: Path) -> None:
    # Given a reply whose condition holds for one number
    stub.replies = ('n: int\nn == 1\ns = str(n) + "e-30"', FIXED_STANDS)

    # When pyct runs the target with summaries on
    # the condition's own ask runs out of 10 s too, and the other asks take about 0.01 s
    flags = ("--llm", "summaries", "--solver-timeout", "3")
    target = "targets.rewrites.text::exponent"
    result = llm_run(stub.port, tmp_path, '{"s": "0"}', *flags, target=target)

    # Then it is kept as the only input it holds for
    assert result.returncode == 0, result.stderr
    assert said(result.stderr, EXPONENT_AT) == [
        f'{EXPONENT_AT}: n == 1, with s = str(n) + "e-30"',
        f"{EXPONENT_AT}: took the wanted side on the only input it holds for",
        f"{EXPONENT_AT}: {FIXED_SAID}",
    ]
