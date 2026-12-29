"""What rewrites say as they go, each fact the moment it happens. ``pyct.run.notes`` hands them on
through ``Tell.noted``, and the command line words each one."""

from __future__ import annotations

from dataclasses import dataclass

from pyct.core.foundation.branch import Site
from pyct.rewrite.check import Checked


@dataclass(frozen=True)
class RewriteRead:
    """The condition the model's reply holds for the condition at ``site``, before it runs."""

    site: Site
    expression: str


@dataclass(frozen=True)
class RewriteTook:
    """The rewrite's input took the side the missed line needs at ``site``: the rewrite is kept,
    and ``checked`` says how its check ended, None when no check counted its inputs: for a
    condition with no fork, unless the solver showed that the rewrite holds for that input only."""

    site: Site
    checked: Checked | None


@dataclass(frozen=True)
class RewriteFailed:
    """Try ``attempt`` at ``site``, the connection's number, failed, and why."""

    site: Site
    attempt: int
    reason: str


@dataclass(frozen=True)
class RewriteImpossible:
    """The model's reply says none of its answers can make the condition at ``site`` take
    ``side``, the one the missed line needs, which ends the tries for that side."""

    site: Site
    side: bool


@dataclass(frozen=True)
class RewriteFixed:
    """The tries for the condition at ``site`` ended with a kept rewrite that the solver showed to
    hold for one input only."""

    site: Site


@dataclass(frozen=True)
class RewriteSkipped:
    """No rewrite runs for the condition at ``site`` at this moment, and why: pyct's process could
    not fork a child for it."""

    site: Site
    reason: str


@dataclass(frozen=True)
class RewriteGivenUp:
    """The condition at ``site`` is given up at this moment before any ask, and why: no input ran
    it, or no parameter is left that a rewrite may read, each holding an object inside a list,
    tuple or dict."""

    site: Site
    reason: str


@dataclass(frozen=True)
class RewriteDropped:
    """A kept rewrite at ``site`` is dropped: input ``number``, from 1, whose ask used it, took the
    other side."""

    site: Site
    number: int


type RewriteNote = (
    RewriteRead
    | RewriteTook
    | RewriteFailed
    | RewriteImpossible
    | RewriteFixed
    | RewriteSkipped
    | RewriteGivenUp
    | RewriteDropped
)
