"""One call's facts, kept as they happen, and the watch told each one.

A call's forks, downgrades and lines used to be read after the call
returned. A call that runs in a process of its own can die before that,
so each fact is kept, and handed to a watch, the moment it happens: what
the watch already holds survives the process.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from pyct.core.entry import losses, pieces, watch
from pyct.core.entry.in_use import summed
from pyct.core.foundation import escapes
from pyct.core.foundation.branch import (
    Branch,
    Downgrade,
    Fact,
    FormulaDrop,
    LossRun,
    PieceRun,
    SinkItem,
    Site,
)
from pyct.results.coverage import Reach
from pyct.results.failure import Failure, FailureKind
from pyct.results.record import DowngradeCount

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

    A fork as it is taken, a fact as the path comes to hold it, and a line the
    first time the call reaches it. A function of the file as the call first
    enters it, with its lines and branches, and a way a branch went the first
    time it goes that way. A downgrade comes with its site and its
    count so far: a count of 1 starts an entry, and a higher count means the
    last entry grew by one. The tally decides what an entry is; a watch only
    mirrors it. ``bound`` comes once, when the call goes past the forks it
    keeps, with the words its line ends on. A recorded run of a piece of the
    target's code comes as the hooks record it (`pyct.core.entry.pieces`), a recorded run of a
    loss site as it is recorded (`pyct.core.entry.losses`), and a loop's formula dropped in the
    call as the hooks drop it (`pyct.core.entry.in_use`). A line in another file of the
    target's package the first time the call reaches it, and a function of such a file as the
    call first enters it, with its lines, each with its file.
    """

    def fork(self, branch: Branch) -> None: ...

    def fact(self, fact: Fact) -> None: ...

    def line(self, number: int) -> None: ...

    def entered(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None: ...

    def went(self, line: int, to: int) -> None: ...

    def downgrade(self, name: str, site: Site, count: int) -> None: ...

    def bound(self, note: str) -> None: ...

    def piece(self, run: PieceRun) -> None: ...

    def loss(self, run: LossRun) -> None: ...

    def drop(self, drop: FormulaDrop) -> None: ...

    def called_line(self, file: str, number: int) -> None: ...

    def called_entered(self, file: str, lines: frozenset[int]) -> None: ...


class Tally:
    """What one call did so far: its lines, its forks, its facts and its downgrades, in call order,
    the functions it entered and the ways their branches went, and the recorded runs of its
    pieces.

    It is the call's sink, so core pushes forks and downgrades into it, and
    the line tracer feeds it lines. Consecutive downgrades of one name at one
    site collapse into one entry as they arrive; a fork between them does not
    split them, because the entries run over the downgrades alone, as the line
    lists them. After the call it is sealed: pyct's own text calls on a tracked
    value, such as writing the failure, are not the target's and record
    nothing.

    Once the call has taken ``MOST_FORKS`` forks it is ``past_bound``: it
    tells the watch so once, and keeps no fork or fact after them nor tells
    the watch of one, while the lines, the downgrades and the recorded runs
    the call reaches are still kept. While it is live, the hooks around the
    target's pieces record into it (`pyct.core.entry.pieces`).
    """

    def __init__(self, watch: Watch | None = None) -> None:
        self.lines: set[int] = set()
        self.branches: list[Branch] = []
        self._entered: set[int] = set()
        self._branches: dict[int, frozenset[int]] = {}
        self._went: set[tuple[int, int]] = set()
        # each fact as the path came to hold it, placed after the forks recorded before it
        self.facts: list[Fact] = []
        self.pieces: list[PieceRun] = []
        # each recorded run of a loss site (`pyct.core.entry.losses`)
        self.losses: list[LossRun] = []
        # each loop's formula dropped in the call (`pyct.core.entry.in_use`)
        self.drops: list[FormulaDrop] = []
        # the lines the call reached in the package's other files, and those of the functions
        # it entered there, by file
        self.called: dict[str, set[int]] = {}
        self.called_entered: dict[str, set[int]] = {}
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
            if isinstance(item, PieceRun | LossRun | FormulaDrop):
                return
            live = _LIVE[0]
            # a place names no check the target ran, so it names no loss
            placed = isinstance(item, Fact) and not item.decided
            if live is not None and live is not self and not placed:
                name = item.name if isinstance(item, Downgrade) else item.lost_as
                live.append(Downgrade(name=name, site=item.site))
                escapes.RECORDED[0] += 1
            return
        if isinstance(item, Branch):
            self._fork(item)
            return
        if isinstance(item, Fact):
            if not self.past_bound:
                self._fact(item)
            return
        if isinstance(item, PieceRun | LossRun):
            self._run(item)
            return
        if isinstance(item, FormulaDrop):
            self._drop(item)
            return
        self._downgrade(item.name, item.site)

    def _run(self, run: PieceRun | LossRun) -> None:
        """Keep a recorded run of a piece or of a loss site, and tell the watch."""
        if isinstance(run, PieceRun):
            self.pieces.append(run)
            if self.watch is not None:
                self.watch.piece(run)
            return
        self.losses.append(run)
        if self.watch is not None:
            self.watch.loss(run)

    def _drop(self, drop: FormulaDrop) -> None:
        """Keep a dropped formula, and tell the watch."""
        self.drops.append(drop)
        if self.watch is not None:
            self.watch.drop(drop)

    def _fork(self, fork: Branch) -> None:
        """Keep a fork, up to `MOST_FORKS`, marked when a loop's formula recorded it or it reads a
        value a formula gave (`pyct.core.entry.in_use.summed`), and tell the watch. Past the bound,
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

    def called_line(self, file: str, number: int) -> None:
        """Keep a line the call reached in another file of the target's package. Only its first
        sight reaches the watch."""
        lines = self.called.setdefault(file, set())
        if number in lines:
            return
        lines.add(number)
        if self.watch is not None:
            self.watch.called_line(file, number)

    def called_enter(self, file: str, lines: frozenset[int]) -> None:
        """Keep a function of another file of the target's package the call entered: its
        lines."""
        self.called_entered.setdefault(file, set()).update(lines)
        if self.watch is not None:
            self.watch.called_entered(file, lines)

    def reach(self) -> Reach:
        """What the call reached beyond its lines, so far."""
        return Reach(
            function_lines=frozenset(self._entered),
            branches=dict(self._branches),
            went=frozenset(self._went),
        )

    def go_live(self, *, alone: bool = False, losses_on: bool = False) -> None:
        """Make this the tally of the call running now, which a value from a call that is over
        names its loss to, and the hooks around the target's pieces record into. The walk keys
        an earlier call handed out are no keys of its path. A call that runs ``alone`` in a
        process of its own uses the loops in use (`pyct.core.entry.in_use`). With ``losses_on``
        the runs of its loss sites are recorded into it (`pyct.core.entry.losses`), and such a
        call that runs ``alone`` uses the loss sites in use (`pyct.core.entry.calls_in_use`)."""
        _LIVE[0] = self
        escapes.forget()
        watch.forget()
        pieces.start(self, alone=alone)
        if losses_on:
            losses.start(self, alone=alone)

    def seal(self) -> None:
        """End the call's tally: whatever comes after is pyct's, not the target's."""
        self.sealed = True
        if _LIVE[0] is self:
            _LIVE[0] = None
            pieces.forget()
            losses.forget()

    def counted(self) -> tuple[DowngradeCount, ...]:
        """The downgrades as the line lists them, one entry per run of one name at one site."""
        return tuple(
            DowngradeCount(name=entry.name, count=entry.count, site=entry.site)
            for entry in self._entries
        )

    def _downgrade(self, name: str, site: Site) -> None:
        last = self._entries[-1] if self._entries else None
        # a site found again is the one object caller_site keeps, so `is` settles most repeats
        if last is not None and last.name == name and (last.site is site or last.site == site):
            last.count += 1
        else:
            self._entries.append(_Entry(name, site))
        if self.watch is not None:
            self.watch.downgrade(name, site, self._entries[-1].count)


class _Entry:
    """One run of calls of one name at one site, counted as they come."""

    __slots__ = ("count", "name", "site")

    def __init__(self, name: str, site: Site) -> None:
        self.name = name
        self.site = site
        self.count = 1
