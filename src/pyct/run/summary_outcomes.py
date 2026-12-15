"""Each called function's state across the run, and what a stuck moment hands back for each entry
summaries take, from what came of each loss site the entry names (``pyct.run.summaries``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pyct.core.foundation.branch import Site
from pyct.results.causes import LOSS_KINDS, Source, SourceKind, WhyEntry
from pyct.results.llm_asks import SummaryState, VersionOrigin
from pyct.run.kept_versions import VersionKey
from pyct.run.stuck import Outcome


@dataclass
class FunctionState:
    """One called function an ask was sent for, or a kept version was taken for, across the run:
    its module and qualified name, its key among the kept versions, None when the run keeps none,
    the version that passed the checks, the runs it was checked on, what came of the last ask
    sent for it or of its kept version, unanswered until an answer is read, and where that
    version came from. An ask the token limit refused sent nothing and changes none of these."""

    name: str
    key: VersionKey | None = None
    version: str | None = None
    checked_on: int | None = None
    last: SummaryState = SummaryState.UNANSWERED
    origin: VersionOrigin = VersionOrigin.MODEL


def sources_of(entry: WhyEntry, kinds: frozenset[SourceKind]) -> list[Source]:
    return [each for each in entry.sources or () if each.kind in kinds]


def outcome(entry: WhyEntry, came: Callable[[Site | None], Outcome]) -> Outcome:
    """``took`` when the function each loss site the entry names called, where a value was lost
    or a list or dict changed, has a checked version;
    ``gave up`` when one's came to nothing (``came``); ``skipped`` else. An entry that names no
    loss site, such as one that names only a loop, is ``gave up`` once no function waits for its
    turn."""
    calls = [came(each.site) for each in sources_of(entry, LOSS_KINDS)]
    if not calls:
        return came(None)
    if Outcome.GAVE_UP in calls:
        return Outcome.GAVE_UP
    if all(each is Outcome.TOOK for each in calls):
        return Outcome.TOOK
    return Outcome.SKIPPED
