"""What a rewrites ask is about, what it gives back, and the provider that answers it.

``RewriteProvider`` is declared here, at its consumer, and implemented in ``pyct.llm.rewrites``.
Decision llm-rewrite-provider-declared-in-rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pyct.results.llm_asks import AskCost, Unanswered


@dataclass(frozen=True)
class Side:
    """A condition as Python writes it, and the side a path takes or a line needs."""

    text: str
    side: bool


@dataclass(frozen=True)
class EarlierTry:
    """A try at this moment and what was wrong with it: the rewrite it gave, or the reply's text
    when it held none, why it failed, and whether the solver answered ``timeout`` or ``unknown``
    on its expression. ``fixed`` marks one that did not fail and is kept, whose reason is that it
    holds for one input only."""

    rewrite: str
    reason: str
    solver_gave_up: bool = False
    fixed: bool = False


@dataclass(frozen=True)
class RewriteRequest:
    """What a rewrites ask is about.

    ``tested`` is the tested function's or class's name, as the user wrote it after ``::``, such
    as ``Cart.total``. ``place`` is the condition's site as the request and the recording name
    it, ``module:line:col`` with the module as the run names it. ``condition`` is the condition
    and the side the missed line needs; ``earlier`` the distinct conditions the path took before
    it, each at its last place, nearest last; ``function`` the qualified name of the function
    that holds it, which may be another than the tested one, or None when the request names
    none; ``code`` that function's source, or the code around the condition; ``args`` each
    parameter with the input's value as JSON, or as Python writes it when JSON cannot hold it,
    and a value that is or holds an object as a placeholder written without running the target's
    code (``pyct.rewrite.request.args_text``); ``answer`` what the solver said, ``timeout``,
    ``unknown`` or ``unsat``, or ``no fork`` for a condition that recorded none; ``tries`` this
    moment's earlier tries, oldest first; and ``holders`` the parameters a rewrite may not read,
    since each holds an object inside a list, tuple or dict.
    """

    tested: str
    place: str
    condition: Side
    earlier: tuple[Side, ...]
    function: str | None
    code: str
    args: tuple[tuple[str, str], ...]
    answer: str
    tries: tuple[EarlierTry, ...] = ()
    holders: tuple[str, ...] = ()


@dataclass(frozen=True)
class RewriteReply:
    """The model's reply as it came, which ``pyct.rewrite.condition`` reads."""

    text: str
    cost: AskCost


class RewriteProvider(Protocol):
    """Rewrites a condition. It never raises for an LLM problem: it returns Unanswered."""

    def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered: ...
