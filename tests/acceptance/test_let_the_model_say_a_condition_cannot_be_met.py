"""Acceptance tests for let-the-model-say-a-condition-cannot-be-met: a reply of ``impossible``
ends the asks about a condition and side for the rest of the run, and a replay does the same.

Each spawns ``pyct run`` with ``--llm summaries`` and its base URLs at a stub on localhost, so no
request leaves the machine.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tests.acceptance.harness import REPO_ROOT, input_lines, summary_line
from tests.acceptance.llm_stub import (
    Stub,
    closed_port,
    llm_lines,
    llm_run,
    recordings,
    serving,
    sources,
)

TEXT = "targets.rewrites.text::exponent"
REWRITES = REPO_ROOT / "targets" / "rewrites"
AT = f"llm: summary for {REWRITES / 'text.py'}:2:7"
SAID = "the model says it cannot make this condition true, so it is not asked about that again"
FLAGS = ("--llm", "summaries", "--solver-timeout", "1")


@dataclass
class Replies(Stub):
    """A stub that answers its n-th request with the n-th of ``replies``, the last one again past
    the end."""

    replies: tuple[str, ...] = ()

    def answer(self, path: str, body: Mapping[str, object]) -> tuple[int, Mapping[str, object]]:
        self.reply = self.replies[min(len(self.received), len(self.replies) - 1)]
        return super().answer(path, body)


def test_impossible_after_a_failed_try_ends_the_tries(tmp_path: Path) -> None:
    # Given a first reply that fails and a second of impossible
    with serving(Replies(replies=("this is not code", "impossible"))) as stub:
        # When pyct runs the target with the condition tool
        result = llm_run(stub.port, tmp_path, '{"s": "0"}', *FLAGS, target=TEXT)

    # Then the model is asked twice, the second time with the failed try, and never again
    assert result.returncode == 0, result.stderr
    first, second = [json.dumps(received.body) for received in stub.received]
    assert "this is not code" not in first
    assert "this is not code" in second

    # and the lines say why each try ended, and no input came from a rewrite
    assert [line for line in llm_lines(result.stderr) if line.startswith(AT)] == [
        f"{AT}, try 1: the reply holds no expression",
        f"{AT}: {SAID}",
    ]
    assert all(line["source"] != "summary" for line in input_lines(result.stdout))


def test_impossible_ends_the_asks_for_the_run_and_a_replay_says_the_same(
    stub: Stub, tmp_path: Path
) -> None:
    # Given a reply of impossible to each ask, and a target whose loop gives an input a pass, none
    # of which covers a new line, so the run is stuck after 5 inputs and again after 5 more
    stub.reply = "impossible"
    target = "targets.rewrites.loops::loops"
    flags = ('{"s": "0", "n": 0}', *FLAGS, "--plateau", "20", "--budget", "none")

    # When pyct runs it with the condition tool, then replays the recording with no model
    ran = llm_run(stub.port, tmp_path, *flags, target=target, timeout=50)
    [recording] = recordings(tmp_path)
    replay = ("--llm-replay", str(recording))
    replayed = llm_run(closed_port(), tmp_path, *flags, *replay, target=target, timeout=50)

    # Then the condition is asked about once in the whole run, and one line names it
    assert (ran.returncode, replayed.returncode) == (0, 0), ran.stderr + replayed.stderr
    line = f"llm: summary for {REWRITES / 'loops.py'}:5:7: {SAID}"
    assert len(stub.received) == 1
    assert [each for each in llm_lines(ran.stderr) if "summary for" in each] == [line]
    # 5 inputs or more after the ask cover no new line, so a second moment came
    after = ran.stderr[ran.stderr.index(line) :]
    assert after.count("\nsolver ") >= 10

    # and the replay gives the same line and the same one ask
    assert [each for each in llm_lines(replayed.stderr) if "summary for" in each] == [line]
    assert sources(replayed.stdout) == sources(ran.stdout)
    assert [_asks(result.stdout) for result in (ran, replayed)] == [(1, 0), (0, 1)]


def _asks(stdout: str) -> tuple[object, object]:
    """The summary line's counts of asks sent and asks replayed."""
    llm = summary_line(stdout)["llm"]
    assert isinstance(llm, dict)
    return llm["asks"], llm["replayed"]
