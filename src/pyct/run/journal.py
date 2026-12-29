"""One input's facts on their way out of the input's process, in shared memory.

The input's process writes each fact the moment the call makes it, and
pyct's process reads them back, as they are committed while that process
runs and the rest once it has ended, however it ended: a crash or a kill
keeps every fact already written (see ``journal_reader``). Shared memory
rather than a pipe, because a write costs a store and not a system call
(0.05 to 0.33 µs a fact against 0.6 to 0.75 µs), a downgrade loop repeats
one fact millions of times, and the input's process never waits for
pyct's to read.

The layout. A header of two words, each a native u64 since both
processes run on one machine: the committed mark, where the complete
records end, and the state, open, full, unencodable, or bounded, with its
note's length above bit 16; then a 1 KiB note saying why the writer
stopped, or for bounded, that the call went past the forks it keeps.
Then records, each an 8-byte little-endian head (u32 payload length, u8
kind) and its payload, padded to 8 bytes:

- start: no payload, written when pyct's side of the input's process is up,
  before the call begins. A journal without one belongs to a process that
  died before pyct's own code there ran.
- line: an i64, the first time the call reaches that line.
- entered: a function of the file the call entered, as JSON ``[lines,
  branches]``: its lines, and each branch as ``[line, ways]``, the lines its
  ways lead to.
- went: two i64, a branch's line and the line it led to, the first time the
  call goes that way.
- side: a side taken at a test (``results.test_sides``), the first time the
  call takes it, as ``journal_reach`` writes it.
- part: one list of an expression, as JSON ``[n, head, ...]``: its number,
  then its items. A leaf is a JSON scalar and a list inside it is ``[n]``,
  the part numbered n. An expression is a graph in which one list can sit
  in many places, and a loop that doubles a value doubles the expression
  written out on every pass, so each list is written once, however many
  places hold it, and read back as one list in all of them.
- fork: JSON ``[expression, taken, file, line, col, raising]``, the
  expression a leaf or ``[n]``, and a seventh item, a bool, for a fork an
  `is` noted with whether it held (``Branch.is_held``). A version's fork,
  one a called function's version recorded or one that reads a value a
  version gave, has a seventh item, that bool or null, and an eighth, the
  names of its versions (``Branch.versions``), sorted.
- fact: a fact the path holds beside its forks (``Fact``), written as a fork
  is, its expression null for a fact that is only a place, and a seventh item
  for its place, written the same way. Its ``after`` is not written: the
  reader counts the fork records before it.
- downgrade: a native u64 count, the site's line and column as two i64,
  then the name and the site's file, a NUL between them, and, for a call
  that changed arguments (``Downgrade.changed``), a NUL and their places
  in decimal, a comma between each two. A repeat of the last entry rewrites
  its count in place.
- carry-on: the same, for a count past 1 the writer could not grow in place,
  because the alarm cut its note of the last entry short. The reader joins
  it to the entry before when that one has its name.
- end: JSON ``null`` for a call that returned, else ``[kind, detail,
  traceback]``.
- drop: a called function's version dropped in the call (``VersionDrop``), as JSON
  ``[file, line, col, name, value, got, reason, run]``, ``run`` null for a
  run not recorded, and the changed argument's place after it for a drop on one.
- loss: a recorded run of a loss site (``LossRun``), as ``journal_losses``
  writes it.

A record's bytes go first and the committed mark moves past them after, so
the journal holds a readable prefix at every instant. Every word the
reader trusts, the mark, the state and a count, changes in one aligned
8-byte store through a word view of the journal, so a kill never finds it
half written. ``struct.pack_into`` would not do: it clears its bytes
before it writes them.

JSON decodes to lists and scalars only, never to an object whose code
runs, which matters because the writer ran the target's code in its own
process; and it writes an int subclass by int's own repr, so no target
code runs on the way out either.

The deadline's alarm can raise inside the writer, between any two lines,
and the writer goes on after it. So a part carries the number it was
given before it was written, and a count grows in place only on the entry
it was written for: whatever the writer's own notes lost, a later fact
still reads back as written.

A journal past its own bytes is a bound on what pyct keeps for one input,
as the tally's bound on forks is: the writer notes it and writes nothing
more, while the input runs on until it ends or its deadline ends it. The
tally's bound is noted too (``bound``), while the writer goes on with the
lines and downgrades. Either bound is the input's own, since its path
outgrew it, so its line ends ``too_long``. The last ``END_ROOM`` bytes are
the call's ending's alone, and it may also take what the recorded runs left
of their room (below), so a call that filled its journal still writes how
it ended, and a pyct bug after the bound still reaches the exit code.
A fact the writer cannot encode stops the writer too, and a record the
reader cannot read stops the reading at its byte; either way the input's
line says pyct failed, since its facts are known to be incomplete. In every
case the facts before the stop stay.

The recorded runs of an input's loss sites have bytes of their own past
the journal's, ``RUN_ROOM`` in the journal pyct maps, so that whether
summaries are switched on never moves where an input's journal fills: the
other records end where they would with no run written, and the note names
the journal's own bytes. A run that does not fit in what is left of that
room is dropped, and the writer goes on. The room holds every run one input
records: a run's record takes at most 4 bytes for each it counts against
``MOST_TEXT`` (``pyct.core.entry.losses.size``), its UTF-8 at most 4 a
character and its head and NULs within what the count
adds, so the runs a journal holds are the runs the input recorded, however
it ran.
"""

from __future__ import annotations

import json
import mmap
import struct
from collections.abc import Mapping
from typing import TypeGuard

from pyct.core.entry.recorded import MOST_TEXT
from pyct.core.foundation.branch import (
    Branch,
    Expression,
    Fact,
    LossRun,
    Site,
    VersionDrop,
)
from pyct.results.failure import Failure
from pyct.results.test_sides import Side
from pyct.run.journal_losses import loss_payload
from pyct.run.journal_reach import side_payload

# the most bytes one input's journal holds. Mapped lazily: an input pays for what it writes
CAPACITY = 256 * 1024 * 1024
# the bytes past those that hold the recorded runs of the input's loss sites, theirs alone
RUN_ROOM = 4 * MOST_TEXT

type Journal = mmap.mmap | bytearray

# the header's words, by index into the journal's native u64 view
COMMITTED, STATE = 0, 1
WORD = struct.Struct("=Q")
NOTE_AT = 16
NOTE_SIZE = 1024
# where the first record starts, after the header
RECORDS = NOTE_AT + NOTE_SIZE

HEAD = struct.Struct("<IB3x")
NUMBER = struct.Struct("<q")
# a way a branch went: its line, and the line it led to
WAY = struct.Struct("<qq")
# a downgrade's count, then its site's line and column
COUNTED = struct.Struct("=Qqq")
# what a downgrade's record holds in its places' field when its calls' answers were not plain data
NOT_PLAIN = "not plain"
LINE, PART, FORK, DOWNGRADE, END, START, CARRY_ON = range(1, 8)
FACT, ENTERED, WENT, DROP, LOSS, SIDE = range(8, 14)
OPEN, FULL, UNENCODABLE, BOUNDED = 0, 1, 2, 3

# the bytes at a journal's end that only the call's ending may take, a long traceback's included;
# a small journal keeps a quarter of its records' bytes instead
END_ROOM = 64 * 1024


class _UnencodableError(Exception):
    """A fact the journal has no encoding for. The writer stops on it."""


class JournalWriter:
    """Writes one input's facts into its journal as they happen. It is the call's ``Watch``.

    It never raises into the target: a fact it cannot keep stops it, with a
    note the reader turns into the input's failure. ``runs`` is how many of
    the buffer's last bytes are the room of the recorded runs of the input's
    loss sites, ``RUN_ROOM`` in the journal pyct maps.
    """

    def __init__(self, buffer: Journal, runs: int = 0) -> None:
        self._buffer = buffer
        # the bytes the runs have of their own, and those their records took
        self._run_room = runs
        self._runs_taken = 0
        self._words = memoryview(buffer)[: len(buffer) // WORD.size * WORD.size].cast("Q")
        self._at = RECORDS
        self._open = True
        self._detached = False
        self._full = False
        self._room = min(END_ROOM, (len(buffer) - runs - RECORDS) // 4)
        # where the last downgrade entry's count sits, and the name and site it counts
        self._count_at: int | None = None
        self._counting: tuple[str, Site, tuple[int, ...], bool] | None = None
        # each list already written, by identity, with the list itself so its id stays its own
        self._parts: dict[int, tuple[int, list[Expression]]] = {}
        self._next_part = 0

    def fork(self, branch: Branch) -> None:
        """Write a fork the call took, and every part of its expression not written yet."""
        site = branch.site
        try:
            expression = self._written(branch.expression)
            fork = [expression, branch.taken, site.file, site.line, site.col, branch.raising]
            if branch.is_held is not None or branch.versions:
                fork.append(branch.is_held)
            if branch.versions:
                fork.append(sorted(branch.versions))
            self._json(FORK, fork)
        # ValueError: an int longer than Python writes out, under a limit the target may lower
        except (_UnencodableError, ValueError) as error:
            self._stop(UNENCODABLE, f"could not keep a fork the input took: {error}")

    def fact(self, fact: Fact) -> None:
        """Write a fact the path came to hold, and every part of it not written yet."""
        site = fact.site
        try:
            expression = self._written(fact.expression)
            held = [expression, fact.taken, site.file, site.line, site.col, fact.raising]
            if fact.place is not None:
                held.append(self._written(fact.place))
            self._json(FACT, held)
        except (_UnencodableError, ValueError) as error:
            self._stop(UNENCODABLE, f"could not keep a fact the input's path holds: {error}")

    def start(self) -> None:
        """Write that pyct's side of the input's process is up and the call is about to begin."""
        self._record(START, b"")

    def line(self, number: int) -> None:
        """Write a line the call reached for the first time."""
        self._record(LINE, NUMBER.pack(number))

    def entered(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None:
        """Write a function of the file the call entered: its lines, and its branches with the
        lines their ways lead to."""
        ways = [[line, sorted(leads)] for line, leads in sorted(branches.items())]
        self._json(ENTERED, [sorted(lines), ways])

    def went(self, line: int, to: int) -> None:
        """Write a way a branch went, the first time the call goes it."""
        self._record(WENT, WAY.pack(line, to))

    def side(self, side: Side) -> None:
        """Write a side taken at a test, the first time the call takes it."""
        self._record(SIDE, side_payload(side))

    def downgrade(
        self,
        name: str,
        site: Site,
        count: int,
        changed: tuple[int, ...] = (),
        not_plain: bool = False,
    ) -> None:
        """Grow the last entry in place when it counts ``name`` at ``site`` with the places
        ``changed``, none for a downgrade that is no call's change, and the same ``not_plain``,
        or write a new one."""
        counting = (name, site, changed, not_plain)
        if count > 1 and self._counting == counting and self._count_at is not None:
            if self._open:
                self._words[self._count_at // WORD.size] = count
            return
        self._counting = None
        at = self._at
        kind = DOWNGRADE if count == 1 else CARRY_ON
        head = COUNTED.pack(count, site.line, site.col)
        places = f"\0{','.join(map(str, changed))}" if changed else ""
        if not_plain:
            # a downgrade that changed an argument is never one of these, so the mark takes
            # the places' field
            places = f"\0{NOT_PLAIN}"
        text = f"{name}\0{site.file}{places}"
        if self._record(kind, head + text.encode(errors="surrogatepass")):
            self._count_at = at + HEAD.size
            self._counting = counting

    def loss(self, run: LossRun) -> None:
        """Write a recorded run of a loss site into the room the runs have of their own, or drop
        it when it does not fit there."""
        self._record(LOSS, loss_payload(run))

    def drop(self, drop: VersionDrop) -> None:
        """Write a called function's version dropped in the call, among the input's own facts."""
        site = drop.site
        fields = [site.file, site.line, site.col, drop.name, drop.value, drop.got, drop.reason]
        argument = [] if drop.argument is None else [drop.argument]
        self._json(DROP, [*fields, drop.run, *argument])

    def bound(self, note: str) -> None:
        """Note that the call went past the forks it keeps, and go on with what it still keeps."""
        if self._open:
            self._note(BOUNDED, note)

    def end(self, failure: Failure | None) -> None:
        """Write how the call ended, into ``END_ROOM`` and what the recorded runs left of their
        room when the journal is full. The reader takes it as the input's own ending.

        One that does not fit goes without its traceback, then with its detail
        cut by half until it fits, so an open or full journal takes its kind: a
        pyct bug must reach the exit code. A detached writer, or one stopped on
        a fact it could not encode, writes no ending; the reader's problem
        makes the latter a pyct bug.
        """
        if failure is None:
            self._json(END, None)
            return
        kind, detail = failure.kind.value, failure.detail
        if self._json(END, [kind, detail, failure.traceback]):
            return
        while not self._json(END, [kind, detail, None]) and detail:
            detail = detail[: len(detail) // 2]

    def detach(self) -> None:
        """Write nothing more. A process the input's process forks calls this in its child."""
        self._open = False
        self._detached = True

    def _written(self, expression: Expression) -> object:
        """The expression as a fork holds it: a leaf, or ``[n]`` once its parts are written.

        Children first, from an explicit stack, because a deep expression would
        pass Python's recursion limit, which the target may also have lowered.
        """
        if not isinstance(expression, list):
            return _leaf(expression)
        stack: list[tuple[list[Expression], bool]] = [(expression, False)]
        opened: set[int] = set()
        while stack and self._open:
            part, children_written = stack.pop()
            if id(part) in self._parts:
                continue
            if children_written:
                self._part(part)
                continue
            if id(part) in opened:
                raise _UnencodableError("it holds itself")
            opened.add(id(part))
            stack.append((part, True))
            stack.extend((child, False) for child in part if isinstance(child, list))
        return [self._parts[id(expression)][0]] if id(expression) in self._parts else None

    def _part(self, part: list[Expression]) -> None:
        """Write one list whose inner lists are all written, under a number of its own."""
        items = [
            [self._parts[id(child)][0]] if isinstance(child, list) else _leaf(child)
            for child in part
        ]
        number = self._next_part
        self._next_part = number + 1
        if self._json(PART, [number, *items]):
            self._parts[id(part)] = (number, part)

    def _json(self, kind: int, value: object) -> bool:
        return self._record(kind, json.dumps(value).encode())

    def _record(self, kind: int, payload: bytes) -> bool:
        """Write one record and commit it. False when the writer is stopped or it does not fit.

        Only the ending may still be written once the journal is full, and only
        it may take the last ``END_ROOM`` bytes. A recorded run takes the room
        the runs have of their own, and one that does not fit there stops
        nothing.
        """
        if self._detached or (not self._open and not (kind == END and self._full)):
            return False
        at = self._at
        taken = HEAD.size + padded(len(payload))
        if kind == LOSS and self._runs_taken + taken > self._run_room:
            return False
        if at + taken > self._end_of(kind):
            if kind != LOSS:
                own = len(self._buffer) - self._run_room
                self._stop(FULL, f"the journal is full at {own} bytes")
            return False
        HEAD.pack_into(self._buffer, at, len(payload), kind)
        self._buffer[at + HEAD.size : at + HEAD.size + len(payload)] = payload
        self._at = at + taken
        self._words[COMMITTED] = at + taken
        # counted once committed, so the alarm landing before then moves the others' end no later
        if kind == LOSS:
            self._runs_taken += taken
        return True

    def _end_of(self, kind: int) -> int:
        """Where a record of the kind must end by: the ending's at the buffer's end, a recorded
        run's before ``END_ROOM``, and any other's before that and what the runs' room has
        left."""
        if kind == END:
            return len(self._buffer)
        if kind == LOSS:
            return len(self._buffer) - self._room
        return len(self._buffer) - self._room - self._run_room + self._runs_taken

    def _stop(self, state: int, note: str) -> None:
        """Note why nothing more is written, and write nothing more. A bound noted before stays
        the note of a full journal, while a fact the writer cannot encode replaces it."""
        if not self._open:
            return
        if state != FULL or self._words[STATE] & 0xFFFF != BOUNDED:
            self._note(state, note)
        self._open = False
        self._full = state == FULL

    def _note(self, state: int, note: str) -> None:
        noted = note.encode("utf-8", "replace")[:NOTE_SIZE]
        self._buffer[NOTE_AT : NOTE_AT + len(noted)] = noted
        self._words[STATE] = state | len(noted) << 16


def _leaf(value: object) -> object:
    """A leaf as JSON holds it. A kind no expression holds cannot be written."""
    if not _is_leaf(value):
        raise _UnencodableError(f"a leaf of type {type(value).__name__}")
    return value


def _is_leaf(value: object) -> TypeGuard[Expression]:
    """A name or literal, a number, a truth value, or null: every leaf an expression holds.

    A float crosses as the double it is: json writes NaN and the infinities
    as ``NaN`` and ``Infinity``, and -0.0 with its sign, and reads each back.
    """
    return value is None or isinstance(value, str | int | float)


def padded(length: int) -> int:
    return -(-length // 8) * 8
