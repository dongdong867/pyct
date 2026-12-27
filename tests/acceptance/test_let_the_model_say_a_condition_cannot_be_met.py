"""Acceptance tests for let-the-model-say-a-condition-cannot-be-met: a reply of ``impossible``
ends the tries at a condition.

Each spawns ``pyct run`` with ``--llm summaries`` and its base URLs at a stub on localhost, so no
request leaves the machine.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tests.acceptance.harness import REPO_ROOT, input_lines
from tests.acceptance.llm_stub import Stub, llm_lines, llm_run, serving

TEXT = "targets.rewrites.text::exponent"
AT = f"llm: summary for {REPO_ROOT / 'targets' / 'rewrites' / 'text.py'}:2:7"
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
        f"{AT}: the model says no input takes the wanted side, so it is not asked about again",
    ]
    assert all(line["source"] != "summary" for line in input_lines(result.stdout))
