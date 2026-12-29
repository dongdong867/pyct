"""What a run says about its LLM tools as it goes, through ``Tell.noted``. Each tool adds its own.

The command line words each note; a note holds only the facts.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyct.results.llm_asks import VersionOrigin
from pyct.rewrite.notes import RewriteNote


@dataclass(frozen=True)
class AskSkipped:
    """A tool's ask got no reply, and why."""

    tool: str
    reason: str


@dataclass(frozen=True)
class ReplyIgnored:
    """A tool's reply held nothing the tool could read, and why."""

    tool: str
    reason: str


@dataclass(frozen=True)
class SeedDropped:
    """The LLM's seed at ``number`` in its reply, from 1, does not run, and why."""

    number: int
    reason: str


@dataclass(frozen=True)
class SeedsKept:
    """The places in the reply, from 1, of the LLM's seeds that run, in the order they run.
    Said before the first of them runs."""

    numbers: tuple[int, ...]


@dataclass(frozen=True)
class LimitReached:
    """The run's tokens reached ``--llm-limit``: no tool asks again this run. Said once."""


@dataclass(frozen=True)
class VersionRead:
    """The version the model's reply holds for the called ``function``, once it passes the form
    check, as the reply wrote it."""

    function: str
    code: str


@dataclass(frozen=True)
class VersionChecked:
    """The version of ``function`` gave the answer of each of its ``runs`` recorded calls, and pyct
    follows the answer it gives: it is kept. ``not_shown`` of those calls had values going in that
    no call its request showed had. ``origin`` says where the version came from."""

    function: str
    runs: int
    not_shown: int = 0
    origin: VersionOrigin = VersionOrigin.MODEL


@dataclass(frozen=True)
class VersionRefused:
    """The version of ``function`` is refused, and why: it is outside the form, or a check found a
    call it got wrong. ``origin`` says where the version came from."""

    function: str
    reason: str
    origin: VersionOrigin = VersionOrigin.MODEL


@dataclass(frozen=True)
class VersionSkipped:
    """No version of ``function`` is asked for or checked at its turn, and why."""

    function: str
    reason: str


@dataclass(frozen=True)
class VersionNotUsed:
    """A version of ``function`` is not put in use, and why: said once its version is checked, or
    in place of an ask when none could come into use."""

    function: str
    reason: str


@dataclass(frozen=True)
class VersionDropped:
    """The version of ``function`` in use was dropped at the run's input ``number``, from 1, and
    why: a call it got wrong, or one that ran past its time limit."""

    function: str
    number: int
    reason: str


# each summaries note names its called function by its module and qualified name, or its call
# that answered None or an object by the call's name
type VersionNote = (
    VersionRead | VersionChecked | VersionRefused | VersionSkipped | VersionNotUsed | VersionDropped
)

# rewrites' own notes are declared in ``pyct.rewrite.notes``, which says them below this layer
type Note = (
    AskSkipped | ReplyIgnored | SeedDropped | SeedsKept | LimitReached | VersionNote | RewriteNote
)
