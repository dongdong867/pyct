"""What a summaries ask about a called function is about and gives back, and the provider that
answers it.

``SummaryProvider`` is declared here, in the run layer that consumes it (``pyct.run.summaries``),
and implemented in ``pyct.llm.summaries``. Decision llm-summary-provider-declared-in-run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pyct.results.llm_asks import AskCost, Unanswered


@dataclass(frozen=True)
class SummaryRequest:
    """What a summaries ask is about.

    ``place`` is where the ask is recorded, the function's module and qualified name, which
    ``function`` holds too. ``source`` is its source, None when it has no file that reads. ``calls``
    are the recorded calls shown, each written ``bin(5) -> '0b101'``, a call that changed a list
    or dict also writing it after the call, and ``not_shown`` counts the recorded runs whose
    values going in no call shown has. ``changes`` says a call shown changed one.

    For a call that answered None or an object, ``function`` is its name, such as
    ``re.match('a+b', _)``, ``takes`` the count of its ``_``, and each call shown is written
    ``('aab') -> an object``. ``takes`` is None for a function asked about by its own name.
    """

    place: str
    function: str
    source: str | None
    calls: tuple[str, ...]
    not_shown: int = 0
    changes: bool = False
    takes: int | None = None


@dataclass(frozen=True)
class SummaryReply:
    """The reply's last fenced code block, as it came; ``ignored`` says why the reply held
    nothing the tool could read, such as no code block."""

    code: str
    cost: AskCost
    ignored: str | None = None


class SummaryProvider(Protocol):
    """Gives a called function's version. It never raises for an LLM problem: it returns
    Unanswered."""

    def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered: ...
