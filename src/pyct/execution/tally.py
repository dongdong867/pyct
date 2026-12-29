"""One call's facts, kept as they happen, and the watch told each one.

A call's forks, downgrades and lines used to be read after the call
returned. A call that runs in a process of its own can die before that,
so each fact is kept, and handed to a watch, the moment it happens: what
the watch already holds survives the process.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from pyct.core.entry import in_use, losses, watch
from pyct.core.entry.in_use import summed
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import (
    Branch,
    Downgrade,
    Fact,
    LossRun,
    SinkItem,
    Site,
    VersionDrop,
)
from pyct.results.coverage import Reach
from pyct.results.failure import Failure, FailureKind
from pyct.results.record import DowngradeCount
from pyct.results.test_sides import Side

# the tally of the call running now in this process, if one is
_LIVE: list[Tally | None] = [None]

# the most forks one call's path keeps. Past it the call's line ends `too_long`, as its own: a
# line lists its forks whole, and the README's isolation rule ends a run within 1.5 s of its
# deadline for a line of 200,000 forks
MOST_FORKS = 200_000


def too_long() -> Failure:
    """The ending of a call whose path went past ``MOST_FORKS``, however the target ended it.

    Its line lists only the forks before the bound, so what came after, its
    own ending included, is not the path the line shows.
    """
    detail = f"the input took more than {MOST_FORKS} forks, the most pyct keeps for one input"
    return Failure(kind=FailureKind.TOO_LONG, detail=detail)


class Watch(Protocol):
    """Who hears each fact of one call, the moment the call makes it.

    A fork as it is taken, a fact as the path comes to hold it, and a line the first time the call
    reaches it. A function of the file as the call first enters it, with its lines and branches, and
    a way a branch went and a side taken at a test the first time the call goes that way. A
    downgrade comes with its site, its count so far and the places of the arguments a call changed
    (``Downgrade.changed``): a count of 1 starts an entry, and a higher count means the last entry
    grew by one. The tally decides what an entry is; a watch only mirrors it. ``bound`` comes once,
    when the call goes past the forks it keeps, with the words its line ends on. A recorded run of a
    loss site comes as it is recorded (`pyct.core.entry.losses`), and a called function's version
    dropped in the call as it is dropped (`pyct.core.entry.calls_in_use`).
    """

    def fork(self, branch: Branch) -> None: ...

    def fact(self, fact: Fact) -> None: ...

    def line(self, number: int) -> None: ...

    def entered(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None: ...

    def went(self, line: int, to: int) -> None: ...

    def side(self, side: Side) -> None: ...

    def downgrade(
        self, name: str, site: Site, count: int, changed: tuple[int, ...], not_plain: bool
    ) -> None: ...

    def bound(self, note: str) -> None: ...

    def loss(self, run: LossRun) -> None: ...

    def drop(self, drop: VersionDrop) -> None: ...


class Tally:
    """What one call did so far: its lines, its forks, its facts and its downgrades, in call order,
    the functions it entered, the ways their branches went and the sides it took at their tests,
    and the recorded runs of its loss sites.

    It is the call's sink, so core pushes forks and downgrades into it, and
    the line tracer feeds it lines. Consecutive downgrades of one name at one
    site that changed the same places collapse into one entry as they arrive; a fork between
    them does not split them, because the entries run over the downgrades alone, as the line
    lists them. After the call it is sealed: pyct's own text calls on a tracked
    value, such as writing the failure, are not the target's and record
    nothing.

    Once the call has taken ``MOST_FORKS`` forks it is ``past_bound``: it
    tells the watch so once, and keeps no fork or fact after them nor tells
    the watch of one, while the lines, the downgrades and the recorded runs
    the call reaches are still kept. While it is live, the runs of its loss sites are recorded
    into it (`pyct.core.entry.losses`).
    """

    def __init__(self, watch: Watch | None = None) -> None:
        self.lines: set[int] = set()
        self.branches: list[Branch] = []
        self._entered: set[int] = set()
        self._branches: dict[int, frozenset[int]] = {}
        self._went: set[tuple[int, int]] = set()
        self._sides: set[Side] = set()
        # each fact as the path came to hold it, placed after the forks recorded before it
        self.facts: list[Fact] = []
        # each recorded run of a loss site (`pyct.core.entry.losses`)
        self.losses: list[LossRun] = []
        # each called function's version dropped in the call (`pyct.core.entry.calls_in_use`)
        self.drops: list[VersionDrop] = []
        self.watch = watch
        self.sealed = False
        self.past_bound = False
        # each entry one object, so the deadline landing between two steps can lose a call,
        # never pair a name with another entry's count
        self._entries: list[_Entry] = []

    def append(self, item: SinkItem, /) -> None:
        """Keep a fork, a fact, a downgrade or a recorded run the call just made. The
        ``BranchSink`` core pushes to.

        A sealed tally keeps nothing, and a recorded run names no loss. A value the target kept
        from this call can still reach it from a later call in the same process, and that
        call's condition is then lost: the call running now names it, a fork by the operation
        that took it: a truth test's `__bool__`, a walk's `__iter__`, an index's `__getitem__`.
        """
        if self.sealed:
            if isinstance(item, LossRun | VersionDrop):
                return
            live = _LIVE[0]
            # a place names no check the target ran, so it names no loss
            placed = isinstance(item, Fact) and not item.decided
            if live is not None and live is not self and not placed:
                kept = isinstance(item, Downgrade)
                live.append(item if kept else Downgrade(name=item.lost_as, site=item.site))
                # no watched call counts a note alone (`Downgrade.not_plain`)
                if not (kept and item.not_plain):
                    escapes.RECORDED[0] += 1
            return
        if isinstance(item, Branch):
            self._fork(item)
            return
        if isinstance(item, Fact):
            if not self.past_bound:
                self._fact(item)
            return
        if isinstance(item, LossRun):
            self._run(item)
            return
        if isinstance(item, VersionDrop):
            self._drop(item)
            return
        self._downgrade(item)

    def _run(self, run: LossRun) -> None:
        """Keep a recorded run of a loss site, and tell the watch."""
        self.losses.append(run)
        if self.watch is not None:
            self.watch.loss(run)

    def _drop(self, drop: VersionDrop) -> None:
        """Keep a dropped version, and tell the watch."""
        self.drops.append(drop)
        if self.watch is not None:
            self.watch.drop(drop)

    def _fork(self, fork: Branch) -> None:
        """Keep a fork, up to `MOST_FORKS`, marked when a version recorded it or it reads a value a
        version gave (`pyct.core.entry.in_use.summed`), and tell the watch. Past the bound,
        the fork is counted alone."""
        # a watched call around the one that forked saw inside it (`pyct.core.entry.watch`)
        escapes.RECORDED[0] += 1
        if self.past_bound:
            return
        if len(self.branches) == MOST_FORKS:
            self.past_bound = True
            if self.watch is not None:
                self.watch.bound(too_long().detail)
            return
        fork = summed(fork)
        self.branches.append(fork)
        if self.watch is not None:
            self.watch.fork(fork)

    def _fact(self, fact: Fact) -> None:
        """Keep a fact, placed after the forks recorded so far, and tell the watch."""
        placed = fact.placed_after(len(self.branches))
        self.facts.append(placed)
        if self.watch is not None:
            self.watch.fact(placed)

    def line(self, number: int) -> None:
        """Keep a line the call reached. Only its first sight reaches the watch."""
        if number in self.lines:
            return
        self.lines.add(number)
        if self.watch is not None:
            self.watch.line(number)

    def enter(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None:
        """Keep a function of the file the call entered: its lines, and its branches with the
        lines their ways lead to."""
        self._entered |= lines
        self._branches.update(branches)
        if self.watch is not None:
            self.watch.entered(lines, branches)

    def went(self, line: int, to: int) -> None:
        """Keep a way a branch went: its line, and the line it led to. Only its first time
        reaches the watch."""
        if (line, to) in self._went:
            return
        self._went.add((line, to))
        if self.watch is not None:
            self.watch.went(line, to)

    def side(self, side: Side) -> None:
        """Keep a side taken at a test. Only its first time reaches the watch."""
        if side in self._sides:
            return
        self._sides.add(side)
        if self.watch is not None:
            self.watch.side(side)

    def reach(self) -> Reach:
        """What the call reached beyond its lines, so far."""
        return Reach(
            function_lines=frozenset(self._entered),
            branches=dict(self._branches),
            went=frozenset(self._went),
            sides=frozenset(self._sides),
        )

    def go_live(self, *, alone: bool = False, losses_on: bool = False) -> None:
        """Make this the tally of the call running now, which a value from a call that is over
        names its loss to. The walk keys an earlier call handed out are no keys of its path, and
        no fork reads a value a version gave yet (`pyct.core.entry.in_use`). With ``losses_on``
        the runs of its loss sites are recorded into it (`pyct.core.entry.losses`), and a call
        that runs ``alone`` in a process of its own uses the versions in use
        (`pyct.core.entry.calls_in_use`)."""
        _LIVE[0] = self
        escapes.forget()
        watch.forget()
        in_use.start()
        if losses_on:
            losses.start(self, alone=alone)

    def seal(self) -> None:
        """End the call's tally: whatever comes after is pyct's, not the target's."""
        self.sealed = True
        if _LIVE[0] is self:
            _LIVE[0] = None
            in_use.forget()
            losses.forget()

    def counted(self) -> tuple[DowngradeCount, ...]:
        """The downgrades as the line lists them, one entry per run of one name at one site."""
        return tuple(
            DowngradeCount(entry.name, entry.count, entry.site, entry.changed, entry.not_plain)
            for entry in self._entries
        )

    def _downgrade(self, lost: Downgrade) -> None:
        last = self._entries[-1] if self._entries else None
        name, site = lost.name, lost.site
        # a site found again is the one object caller_site keeps, so `is` settles most repeats
        repeats = last is not None and last.name == name and last.changed == lost.changed
        if last is not None and repeats and (last.site is site or last.site == site):
            last.count += 1
            # an entry counts both kinds as one: it is not plain while every call of it was not
            last.not_plain = last.not_plain and lost.not_plain
        else:
            last = _Entry(name, site, lost.changed, lost.not_plain)
            self._entries.append(last)
        if self.watch is not None:
            self.watch.downgrade(name, site, last.count, lost.changed, last.not_plain)


class _Entry:
    """One run of calls of one name at one site that changed the same places, counted as they
    come."""

    __slots__ = ("changed", "count", "name", "not_plain", "site")

    def __init__(self, name: str, site: Site, changed: tuple[int, ...], not_plain: bool) -> None:
        self.name = name
        self.site = site
        self.changed = changed
        self.not_plain = not_plain
        self.count = 1
