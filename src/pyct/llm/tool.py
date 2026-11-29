"""One LLM tool as the connection sees it: its name, its reply's output-token cap, and its wait."""

from __future__ import annotations

from dataclasses import dataclass

# the seconds one ask may wait for its reply, the worker's start included, unless its tool says
WAIT_SECONDS = 30.0


@dataclass(frozen=True)
class Tool:
    """A tool's name, as ``--llm`` writes it, the most tokens its reply may use, and the most
    seconds its ask may wait for that reply."""

    name: str
    out_tokens: int
    seconds: float = WAIT_SECONDS
