"""A fork the target took, a fact its path holds, a condition it lost, and where they go."""

from __future__ import annotations

import itertools
import os
import sys
import types
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

# a condition, operator first. A leaf is a parameter's name or the access that reaches a value
# inside one: ["<", "x", 10], [">", ["[]", "items", 0], 5]. A float literal is the exact double
# the target held, NaN, the infinities and -0.0 included. None is a slice's missing bound,
# ["[:]", "s", 2, None], and prints as null
type Expression = list[Expression] | str | int | float | bool | None

# the head of a read of a list that can hold a float or a bool, by the kind of item Python read:
# ["[float]", "xs", "i"]. Python compares an int with a float, so a path cannot say which kind a
# read is, and the solver takes the kind from this head. A read of any other list is "[]"
READ_HEADS: Mapping[str, str] = {
    "int": "[int]",
    "str": "[str]",
    "float": "[float]",
    "bool": "[bool]",
}

_READ_HEAD_NAMES = frozenset(READ_HEADS.values())

# the head of each step an access takes from a parameter to a value inside it: a key or an
# index, ["[]", container, key], and an attribute, ["getattr", object, "'name'"]
ACCESS_STEPS = frozenset({"[]", "getattr"})

# the kinds that make a list's reads say their kind
FLOAT_AND_BOOL = frozenset({"float", "bool"})


def as_the_code_read_it(expression: Expression) -> Expression:
    """The expression with each read that says its kind written as any read is, ``["[]", A, i]``:
    the kind is the solver's, and a line names a read as the target wrote it."""
    if not isinstance(expression, list):
        return expression
    root: list[Expression] = [None]
    stack: list[tuple[list[Expression], list[Expression], int]] = [(expression, root, 0)]
    while stack:
        part, into, at = stack.pop()
        made = list(part)
        head = made[0] if made else None
        if isinstance(head, str) and head in _READ_HEAD_NAMES:
            made[0] = "[]"
        into[at] = made
        stack.extend(
            (item, made, place) for place, item in enumerate(made) if isinstance(item, list)
        )
    return root[0]


# whether a list is a leaf: the access that names a value inside an argument, which a condition
# names as a value, never opens as an operation, and counts as one node
type IsLeaf = Callable[[Expression], bool]

# pyct's own package directory: every frame inside it is pyct, not the target.
# Unresolved, because a frame's co_filename is the unresolved __file__ it was compiled from.
PYCT_DIR = f"{Path(__file__).parent.parent.parent}{os.sep}"
# the folder that holds pyct's package: a fresh interpreter imports pyct from here, so it runs
# the pyct this process runs
PYCT_ROOT = str(Path(__file__).parent.parent.parent.parent)


@dataclass(frozen=True)
class Site:
    """Where in the target a fork happened. ``col`` is 0-based."""

    file: str
    line: int
    col: int


@dataclass(frozen=True)
class Branch:
    """One fork: the condition, the side the run took, and the position.

    ``raising`` marks a fork recorded before an operation that may raise, such
    as division's zero fork, rather than where a value is tested for truth.
    Both can sit at one column, as in ``if s[0] != s[0]:``, so only the mark
    tells whose side a fork took.

    ``lost_as`` names the operation that took it, which a call that is over names its loss by
    when a value it kept records one (see ``execution.tally``). It is not part of the fork, and
    it is not printed.

    ``is_held`` is set on a fork an `is` records as it tests its operand, and says whether the
    `is` held on that pass; None on any other fork. see-why reads an `is` test's sides from it
    (``results.senses``). Like ``lost_as``, it is not part of the fork, and it is not printed.

    ``versions`` names, by the called function's module and qualified name, each version that
    made the fork: the one running as it was recorded, and each that gave a value its condition
    reads (``pyct.core.entry.in_use.summed``). Like ``lost_as``, it is not part of the fork, and
    it is not printed.
    """

    expression: Expression
    taken: bool
    site: Site
    raising: bool = False
    lost_as: str = field(default="__bool__", compare=False)
    is_held: bool | None = field(default=None, compare=False)
    versions: frozenset[str] = field(default=frozenset(), compare=False)

    @property
    def summary(self) -> bool:
        """Whether a called function's version made the fork, so that an input aimed at it is the
        version's."""
        return bool(self.versions)

    @property
    def where(self) -> ForkSite:
        """The fork's site, told apart from another kind of fork at the same column."""
        return ForkSite(self.site, self.raising)


@dataclass(frozen=True)
class Fact:
    """Something the path holds that no input taking it can change, kept beside the forks.

    ``expression`` is a check whose answer pyct's own values already knew when the target ran
    it, held in the sense Python took (``taken``), or None for a fact that is only a place.
    ``place`` is which key a walk over a dict read at its place (see ``core.dict_reads``), or
    None; a lookup's, which holds whether or not a fork reads the value there, is written
    ``["given", place]``. A fact is never a fork: no input line lists it, pyct never aims at
    it, and the solver holds it true as recorded and never negates it.

    ``after`` is how many forks the input recorded before it, which the tally sets: a plan
    aimed at fork ``d`` keeps the facts whose ``after`` is at most ``d``. ``lost_as`` names the
    operation, as a fork's does.
    """

    expression: Expression
    taken: bool
    site: Site
    raising: bool = False
    place: Expression = None
    after: int = 0
    lost_as: str = field(default="__bool__", compare=False)

    @property
    def decided(self) -> bool:
        """Whether the fact is a check whose answer pyct already knew, rather than a place only."""
        return self.expression is not None

    def placed_after(self, forks: int) -> Fact:
        """This fact, recorded after ``forks`` forks."""
        return Fact(
            self.expression, self.taken, self.site, self.raising, self.place, forks, self.lost_as
        )

    @property
    def where(self) -> ForkSite:
        """The fact's site, told apart from an operation's fork before a raise at the same
        column."""
        return ForkSite(self.site, self.raising)


@dataclass(frozen=True)
class ForkSite:
    """A fork's site, and whether it is an operation's before a raise.

    What tells two forks at one column apart: ``if s[0] != s[0]:`` records
    the index's fork and the test's at the same line and column.
    """

    site: Site
    raising: bool = False


@dataclass(frozen=True)
class Downgrade:
    """One operation pyct has not taught, and where it was called.

    ``name`` is a method name or a dunder. ``site`` is found as a fork's is:
    the innermost code outside pyct that made the call. ``changed`` holds, for a watched call
    that changed a tracked list or dict it was given, the place of each such argument among
    those the watch was given, its receiver at 0 (`pyct.core.entry.changed_arguments`).
    ``not_plain`` says a watched call's answer was not plain data, as None or an object, which
    no rewrite stands for. Such a downgrade is a note for the reader of the results: apart from
    the downgrade line, the missed line's source and the skip line, a run does what it would
    without it. It escapes no walk key, no call counts it as recorded inside itself, a
    condition's sources are read past it, and a check of model code takes no reason from it.
    """

    name: str
    site: Site
    changed: tuple[int, ...] = ()
    not_plain: bool = False


@dataclass(frozen=True)
class GoingIn:
    """A value going into a run of a loss site, by its position's name: its value then, as JSON
    text, whether it was a tracked value, and, for an argument a watched call passed by keyword,
    that keyword."""

    name: str
    value: str
    tracked: bool
    keyword: str | None = None


@dataclass(frozen=True)
class Changed:
    """The value a run of a loss site gave, by its name, ``answer``, as JSON text."""

    name: str
    value: str


class LossKind(StrEnum):
    """Where a loss site lost its value: an operation of a tracked value pyct has not taught, a
    `math` call pyct does not follow, or a watched call into code pyct cannot see inside."""

    OPERATION = "operation"
    MATH = "math"
    CALL = "call"


@dataclass(frozen=True)
class Callee:
    """The callee of a watched call: its module and qualified name, and, for a Python function,
    the file and first line of its code."""

    module: str
    qualname: str
    file: str | None = None
    line: int | None = None

    @property
    def name(self) -> str:
        """Its module and qualified name, such as ``builtins.int.__pow__``, which every call site
        of one function shares."""
        return f"{self.module}.{self.qualname}"


@dataclass(frozen=True)
class LossRun:
    """One recorded run of a loss site (`pyct.core.entry.losses`): the site, the downgrade's name,
    its kind, each value going in, by its position, ``arg1`` first, its JSON text, whether it
    was tracked and the keyword it was passed by, if any, and the one changed name, ``answer``,
    with the answer's JSON text. A watched call's run names its callee.

    A run with ``unfit`` set records a call whose answer was not plain data, by what it was,
    ``None`` or an object's words such as ``a Decimal``: it names the callee and holds no answer.
    ``call`` is the call with its fixed arguments written in and ``_`` for each tracked one, such
    as ``re.match('a+b', _)``, and ``going_in`` holds the tracked ones alone, in the order of
    those ``_``. A run with no ``call`` holds no value (`pyct.core.entry.call_names`)."""

    site: Site
    name: str
    kind: LossKind
    going_in: tuple[GoingIn, ...]
    changed: tuple[Changed, ...]
    callee: Callee | None = None
    unfit: str | None = None
    call: str | None = None


class DropReason(StrEnum):
    """Why a called function's version was dropped in an input: the answer it gave is not the
    real call's, it raised, or it ran past its time limit or the input's deadline."""

    MISMATCH = "mismatch"
    RAISED = "raised"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class VersionDrop:
    """A called function's version dropped in an input, at a run of a loss site that called it
    (`pyct.core.entry.calls_in_use`).

    ``site`` is the site's file, line and column, and ``name`` the called
    function's module and qualified name (`Callee.name`). ``value`` is the
    real call's answer as Python writes it, and ``got`` the version's answer
    as Python writes it, the raise's type name, or empty when it ran past its
    time limit. ``run`` is the position of the run it was dropped on among the
    input's recorded runs of the site, from 0, or None when that run is not
    recorded. ``argument`` is the place, counted from 1 with a method's receiver as 1, of the
    list or dict the version changed otherwise than the real call, None for a drop on the
    answer; ``value`` and ``got`` are then that list or dict as the call and as the version
    changed it.
    """

    site: Site
    name: str
    value: str
    got: str
    reason: DropReason
    run: int | None = None
    argument: int | None = None


# what a sink holds: the forks, the facts, the downgrades, the recorded runs of loss sites, and the
# versions dropped, in the order they happened
type SinkItem = Branch | Fact | Downgrade | LossRun | VersionDrop


class BranchSink(Protocol):
    """Where forks, facts, downgrades and loss sites' recorded runs go, in the order they happened.

    core defines the one method and pushes, never reads. A plain list
    serves in tests; a real tree serves in a run. The parameter is
    positional-only, which is how ``list.append`` takes it.
    """

    def append(self, item: SinkItem, /) -> None: ...


# each instruction's site, by its code's id and offset, found once: a loop that forks or
# downgrades at one place asks on every pass, and finding the column walks the code's
# positions. The code is held weakly, so an id a freed code leaves behind is never read as it
_SITES: dict[tuple[int, int], tuple[weakref.ref[types.CodeType], Site]] = {}


# the last instruction a site was found for, and its site: a loop's repeat asks for it. One
# tuple, set in one store, so the alarm landing mid-update never pairs one with another's site
_LAST: list[tuple[types.CodeType | None, int, Site]] = [(None, -1, Site(file="", line=0, col=0))]

# set while a called function's version runs, to the loss site, where each fork, fact and downgrade
# it records is placed
_PLACED_AT: list[Site | None] = [None]


def placed_at[T](site: Site, call: Callable[[], T]) -> T:
    """``call()``, each site it asks `site_of` for being ``site``: a loss site's for the version
    that stands for its answer, so each fork, fact and downgrade the version records sits there."""
    before = _PLACED_AT[0]
    try:
        _PLACED_AT[0] = site
        return call()
    finally:
        _PLACED_AT[0] = before


def caller_site() -> Site:
    """The position of the innermost frame outside pyct.

    A fork belongs to the target that tested the condition, so the walk
    steps over pyct's own frames. The column comes from the running
    instruction's position, which spans the expression being tested.
    """
    return site_of(sys._getframe(1))


def site_of(frame: types.FrameType | None) -> Site:
    """The position of ``frame``, or of the innermost frame outside pyct that called it.

    A caller that knows its own caller hands that frame in, which spares the
    walk one step on a path a loop runs on every pass. While a version runs it is the site
    `placed_at` gives.
    """
    placed = _PLACED_AT[0]
    if placed is not None:
        return placed
    # the last site found is outside pyct, so a repeat of it needs no walk
    last_code, last_at, last_site = _LAST[0]
    if frame is not None and frame.f_code is last_code and frame.f_lasti == last_at:
        return last_site
    while frame is not None and frame.f_code.co_filename.startswith(PYCT_DIR):
        frame = frame.f_back
    if frame is None:
        raise RuntimeError("no frame outside pyct to record the fork against")
    code, at = frame.f_code, frame.f_lasti
    held = _SITES.get((id(code), at))
    if held is not None and held[0]() is code:
        site = held[1]
    else:
        # f_lasti counts bytes, co_positions() counts two-byte instructions, as in traceback.py
        _, _, col, _ = next(itertools.islice(code.co_positions(), at // 2, None))
        site = Site(file=code.co_filename, line=frame.f_lineno, col=0 if col is None else col)
        _SITES[(id(code), at)] = (weakref.ref(code), site)
    _LAST[0] = (code, at, site)
    return site


# the last downgrade recorded, with the instruction outside pyct that made it: a loop that loses
# one condition on every pass records the one object again. One tuple, set in one store
_LAST_LOST: list[tuple[types.CodeType | None, int, Downgrade | None]] = [(None, -1, None)]


def lost_at(name: str, frame: types.FrameType) -> Downgrade:
    """The downgrade ``name`` made from ``frame``, or from the frame outside pyct that called it.

    The same call at the same instruction is the same downgrade, so it is
    built once and handed back while the calls repeat. While a version runs it sits at the site
    `placed_at` gives, and is kept for no repeat.
    """
    placed = _PLACED_AT[0]
    if placed is not None:
        return Downgrade(name=name, site=placed)
    code, at, last = _LAST_LOST[0]
    if last is not None and frame.f_code is code and frame.f_lasti == at and last.name == name:
        return last
    lost = Downgrade(name=name, site=site_of(frame))
    # site_of kept the frame outside pyct it read the site from
    held_code, held_at, _ = _LAST[0]
    _LAST_LOST[0] = (held_code, held_at, lost)
    return lost
