"""Acceptance tests for do-not-ask-the-same-question-again: a condition whose tries all failed is
not asked about at a later moment while its first request stays the same, so the tokens go to
another condition.

Each spawns ``pyct run`` with ``--llm summaries`` and its base URLs at a stub on localhost, so no
request leaves the machine.
"""

import json
import re
from pathlib import Path

from tests.acceptance.harness import run_pyct
from tests.acceptance.llm_stub import KEY_VARIABLES, Stub, llm_env, llm_lines, llm_run

FLAGS = ("--llm", "summaries", "--solver-timeout", "10", "--plateau", "20", "--budget", "none")
SEED = '{"s": "0", "n": 0}'
# a reply that holds no expression, so its try fails with nothing run
FAILS = "this is not code"
# `n` is lost at `bin`, so line 7 is no condition for `--llm summaries`, and line 8 runs only once
# the loop's inputs reach 8 passes, after the first moment
LATE = """def codes(s, n):
    count = 0
    while count < n:
        count += 1
    if float(s) == 1e-30:
        return 1
    if len(bin(n)) > 5:
        if float(s) == 2e-30:
            return 2
    return 0
"""


def places(stub: Stub) -> list[str]:
    """The place each request the stub got is about, in order."""
    found = [
        re.search(r"Condition at ([\w.]+:\d+:\d+): ", json.dumps(r.body)) for r in stub.received
    ]
    return [match[1] if match else "" for match in found]


def test_a_condition_whose_tries_all_failed_is_asked_about_4_times_in_the_run(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a stub whose every reply fails, and a target whose loop gives an input a pass, none
    # of which covers a new line, so the run is stuck after 5 inputs and again later
    stub.reply = FAILS

    # When pyct runs it with the condition tool
    ran = llm_run(stub.port, tmp_path, SEED, *FLAGS, target="targets.rewrites.loops::loops")

    # Then the condition is asked about 4 times in the whole run
    assert ran.returncode == 0, ran.stderr
    assert places(stub) == ["targets.rewrites.loops:5:7"] * 4
    # and 10 inputs or more after the last ask cover no new line, so a second moment came
    last = [line for line in llm_lines(ran.stderr) if ", try 4: " in line]
    assert len(last) == 1
    assert ran.stderr.partition(last[0])[2].count("\nsolver {") >= 10


def test_the_tokens_a_second_round_would_use_go_to_another_condition(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a condition whose tries all fail, another first run after the first moment, and a
    # token limit that 8 asks of 150 tokens each reach
    (tmp_path / "late.py").write_text(LATE)
    stub.reply = FAILS

    # When pyct runs it with the condition tool
    ran = run_pyct(
        "late::codes",
        *(SEED, *FLAGS, "--llm-limit", "1200"),
        cwd=tmp_path,
        unset=KEY_VARIABLES,
        env=llm_env(tmp_path / "cache", stub.port),
    )

    # Then the second round's tokens go to the other condition
    assert ran.returncode == 0, ran.stderr
    assert places(stub) == ["late:5:7"] * 4 + ["late:8:11"] * 4
