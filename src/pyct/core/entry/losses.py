"""The runs of each loss site an input records, with summaries switched on.

A loss site is the site of a downgrade of one of three kinds (`LossKind`):
an operation pyct has not taught on a tracked int, float, bool or str, in
any code, which `pyct.core.foundation.values` hands on through the slot
`start` fills (`HEARS`); a `math` call pyct does not follow
(`pyct.core.entry.math_calls`); and a watched call
(`pyct.core.entry.watch`), or a lookup pyct does not follow, a dict's `get`
or an index read (`pyct.core.entry.lookups`). While an input that records them is live, from
`start` to `forget`, each of the first `MOST_RUNS` runs of each site in
that input is recorded into the sink `start` was given, as a `LossRun`:
each value going in, by its position, as JSON text and whether it was a
tracked value, the answer the target got, and the function it called
(`Callee`): an operation's is the method its receiver's base type runs, a
`math` call's the `math` function, a watched call's its callee, a lookup's the
method of its container's base type, such as `dict.get`. An operation's
values going in are its receiver, then its other operands and arguments, read
after the operation; a watched call's are every argument of the call, a constant
as not tracked and a keyword argument with its name, each written as JSON text
as the watch is given it, a constant along with them, while its call has started
fewer than `MOST_RUNS` times in the input, and, for a bound method or a method
written in C that belongs to an object, its receiver first; a lookup's are its
container, then the arguments it got. A watched call's run also holds each
tracked list or dict it changed, as JSON text after the call, under its place's
name among the values going in (`pyct.core.entry.going_in.Arguments`). A
lookup's run is recorded only for an answer that is plain data
(`is_plain_data`). A run is kept only when each value
is plain JSON data shorter than `MOST_VALUE`, a tuple not being such data
but for an answer whose type is exactly ``tuple``, written as a JSON array, and
while it fits in what the input's recorded runs may count together,
`MOST_TEXT` by `size`. When two downgrade names
share a site, the first one recorded there is the site's. Nothing here
raises into the target.

Each loss goes first to the versions in use (`pyct.core.entry.calls_in_use`), which hand back
what the target gets, the real answer, tracked for a call of a function with a version in use,
which records no downgrade, and whether the version stood for the call. The run a version is
dropped on is recorded also past the first `MOST_RUNS`, and the drop follows it in the sink, with
the run's position among the input's recorded runs of the site. While a version runs, no run is
recorded.

A watched call whose answer is not plain data, as None or an object, goes to no version: its
run says what the answer was, under the call's name with its fixed arguments written in
(`pyct.core.entry.call_names`), and holds the tracked values going in (`unfit_call`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import types
from collections.abc import Callable

from pyct.core.entry import in_use
from pyct.core.entry.call_names import (
    DESCRIPTORS,
    TYPE_MODULE,
    TYPE_QUALNAME,
    named_call,
)
from pyct.core.entry.going_in import (
    Arguments,
    Written,
    all_written,
    by_keyword,
    changes_of,
    operand_values,
    written,
)
from pyct.core.entry.in_use import ANSWER, VERSIONS_IN_USE, answer_kind
from pyct.core.entry.plain_json import answer_text
from pyct.core.entry.recorded import MOST_RUNS, MOST_TEXT, MOST_VALUE, RUN_COUNT, VALUE_COUNT
from pyct.core.foundation.branch import (
    BranchSink,
    Callee,
    Changed,
    Downgrade,
    GoingIn,
    LossKind,
    LossRun,
    Site,
)
from pyct.core.foundation.heard_losses import HEARS
from pyct.core.foundation.values import BASES
from pyct.core.numbers.bools import ConcolicBool
from pyct.core.numbers.floats import ConcolicFloat
from pyct.core.numbers.ints import ConcolicInt
from pyct.core.strs.strs import ConcolicStr

# the receivers whose untaught operations are loss sites
_SCALARS = frozenset({ConcolicInt, ConcolicFloat, ConcolicBool, ConcolicStr})
# the types plain data is made of, and the containers that may hold them
_PLAIN = frozenset({int, float, bool, str, bytes})
_CONTAINERS = frozenset({list, tuple, set, frozenset})
_id, _set, _dict, _type = id, set, dict, type


class _Losses:
    """The live input's recording: where its runs go, the first name at each site, the runs
    tried and the runs kept at each site, what the kept runs count together, how often each
    watched call started, by its frame's code and instruction, and whether its call uses the
    versions in use, never unless it runs alone."""

    __slots__ = ("calls", "codes", "kept", "names", "sink", "text", "tried", "unfit", "versions")

    def __init__(self) -> None:
        self.sink: BranchSink | None = None
        self.versions = False
        self.clear()

    def clear(self) -> None:
        self.names: dict[Site, str] = {}
        self.tried: dict[Site, int] = {}
        self.kept: dict[Site, int] = {}
        self.text = 0
        self.calls: dict[tuple[int, int], int] = {}
        # each code a watched call's start is counted by, held so its id stays its own
        self.codes: list[types.CodeType] = []
        # each site and callee's unfit runs recorded, by what tells one from another
        self.unfit: dict[tuple[Site, Callee | None], set[object]] = {}


_LOSSES = _Losses()
# core's module of the versions in use, once loaded (`load_calls_in_use`)
_CALLS: list[types.ModuleType | None] = [None]


def start(sink: BranchSink, *, alone: bool = False) -> None:
    """An input that records loss runs goes live: from now on each site's runs go into ``sink``,
    from none, and its call uses the versions in use when it runs ``alone`` in a process of its
    own (`pyct.core.entry.calls_in_use`)."""
    _LOSSES.clear()
    _LOSSES.sink = sink
    HEARS[0] = _operation
    _LOSSES.versions = alone and bool(VERSIONS_IN_USE)
    if _LOSSES.versions:
        load_calls_in_use().start(sink, alone=True)


def forget() -> None:
    """The live input ends: nothing is recorded until the next `start`."""
    HEARS[0] = None
    _LOSSES.sink = None
    _LOSSES.clear()
    if _LOSSES.versions:
        load_calls_in_use().forget()
        _LOSSES.versions = False


def load_calls_in_use() -> types.ModuleType:
    """Core's module of the versions in use, imported the first time only, so that a plain run
    loads none of it: by an upper layer as a version first comes into use in pyct's own process,
    so that each forked input has it, or as a fresh interpreter is handed one, else by `start`."""
    module = _CALLS[0]
    if module is None:
        from pyct.core.entry import calls_in_use

        module = _CALLS[0] = calls_in_use
    return module


def keeps_given(callee: object) -> bool:
    """Whether a watched call of ``callee`` keeps its arguments as it is given them: its function
    has a version in use in the live input (`pyct.core.entry.calls_in_use.in_use_now`)."""
    if not _LOSSES.versions:
        return False
    with contextlib.suppress(Exception):
        found = callee_of(callee)
        return found is not None and load_calls_in_use().in_use_now(found.name)
    return False


def _operation(lost: Downgrade, operands: tuple[object, ...], answer: object) -> object:
    """An operation's loss, on a tracked receiver, ``operands[0]``, which runs the method its
    receiver's base type runs: what the target gets."""
    if not operands or _type(operands[0]) not in _SCALARS:
        return answer
    return _heard(
        lost,
        Arguments(operands),
        answer,
        lambda: operation_callee(_type(operands[0]), lost.name),
        lambda callee: _run(
            lost, LossKind.OPERATION, operand_values(operands), _answered(answer), callee
        ),
    )[0]


def _named(callee: Callable[[], Callee | None]) -> Callable[[], Callee | None]:
    """``callee`` as a call that gives None when it raises: a loss never ends in an error of
    its own in the target."""

    def named() -> Callee | None:
        with contextlib.suppress(Exception):
            return callee()
        return None

    return named


@functools.cache
def operation_callee(receiver: type, name: str) -> Callee | None:
    """The method that ``receiver``'s base type runs for the operation ``name``, by the module and
    qualified name of the class that holds it, so a bool's `__lshift__` is int's."""
    return callee_of(getattr(BASES[receiver], name))


def math_lost(lost: Downgrade, args: tuple[object, ...], answer: object, callee: object) -> object:
    """A `math` call's loss, given its arguments, by position then by keyword, and the `math`
    function it called: what the target gets."""
    if _LOSSES.sink is None:
        return answer
    return _called(lost, LossKind.MATH, callee, args, answer)


def lookup_lost(
    lost: Downgrade, method: object, operands: tuple[object, ...], answer: object
) -> object:
    """A lookup's loss, given the method of the container's base type it ran and its operands,
    the container then the arguments the lookup got: what the target gets."""
    if _LOSSES.sink is None or not is_plain_data(answer):
        return answer
    return _called(lost, LossKind.CALL, method, operands, answer)


def _called(
    lost: Downgrade, kind: LossKind, callee: object, args: tuple[object, ...], answer: object
) -> object:
    """The loss of a call of ``callee`` on ``args``, heard as a run of ``kind``: what the target
    gets. A run of `LossKind.CALL` keeps no values when one of them is not kept, which says the
    function was called and is not asked about, as a watched call's run does."""

    def run(found: Callee | None) -> LossRun | None:
        values = operand_values(args)
        if values is None and kind is LossKind.CALL:
            values = ()
        return _run(lost, kind, values, _answered(answer), found)

    return _heard(lost, Arguments(args), answer, lambda: callee_of(callee), run)[0]


def is_plain_data(value: object) -> bool:
    """Whether a value is a plain int, float, bool, str or bytes, or a container of only those,
    each container read once."""
    stack = [value]
    read: set[int] = _set()
    while stack:
        part = stack.pop()
        kind = _type(part)
        if kind in _PLAIN:
            continue
        if kind not in _CONTAINERS and kind is not _dict:
            return False
        if _id(part) in read:
            continue
        read.add(_id(part))
        if kind is _dict:
            stack.extend(part.keys())  # pyrefly: ignore[missing-attribute]
            stack.extend(part.values())  # pyrefly: ignore[missing-attribute]
        else:
            stack.extend(part)  # pyrefly: ignore[bad-argument-type]
    return True


def receivers_of(callee: object) -> list[object]:
    """The object a bound method or a method written in C belongs to, as a list of one; none for
    any other callee, a function of a module, a static method and a class method included, since
    a class method's name already names its class."""
    kind = _type(callee)
    # a subtype counts: a method of a C type that records its defining class is one
    if not issubclass(kind, (types.MethodType, types.BuiltinMethodType)):
        return []
    owner = callee.__self__  # pyrefly: ignore[missing-attribute]
    return [] if owner is None or issubclass(_type(owner), (types.ModuleType, type)) else [owner]


def watching(frame: types.FrameType, callee: object) -> Written | None:
    """A watched call of ``callee`` starts in ``frame``: what its arguments are written into as
    the watch is given them, its receiver in first, while the call has started fewer than
    `MOST_RUNS` times in the live input; else None."""
    if _LOSSES.sink is None:
        return None
    with contextlib.suppress(Exception):
        code = frame.f_code
        key = (id(code), frame.f_lasti)
        started = _LOSSES.calls.get(key, 0)
        if started >= MOST_RUNS:
            return None
        if not started:
            _LOSSES.codes.append(code)
        _LOSSES.calls[key] = started + 1
        return Written(receivers_of(callee))
    return None


def unfit_call(
    lost: Downgrade,
    callee: object,
    answer: object,
    written: Written | None,
    keywords: tuple[str, ...],
) -> None:
    """Record that a watched call of ``callee`` answered something other than plain data, which
    no rewrite stands for: a run with what the answer was, the call's name and its tracked
    values going in (`pyct.core.entry.call_names`), each different one once in the live input,
    outside the count of the site's runs and within `MOST_TEXT`. It has no name and no values
    when pyct cannot write the call down. Past the call's first starts, ``written`` None, only
    the first run of a site and callee is recorded, so too with neither. None while a version
    runs, whose calls the target does not make."""
    sink = _LOSSES.sink
    if sink is None or in_use.USING.forming:
        return
    with contextlib.suppress(Exception):
        found = callee_of(callee)
        seen = _LOSSES.unfit.get((lost.site, found))
        if written is None and seen is not None:
            return
        made = None
        if written is not None and found is not None:
            made = named_call(callee, found, written.parts, keywords)
        name, values = made or (None, ())
        words = "None" if answer is None else answer_kind(answer)
        seen = _LOSSES.unfit.setdefault((lost.site, found), set())
        if (words, name, values) in seen:
            return
        run = LossRun(lost.site, lost.name, LossKind.CALL, values, (), found, words, name)
        if _LOSSES.text + size(run) <= MOST_TEXT:
            seen.add((words, name, values))
            _LOSSES.text += size(run)
            sink.append(run)


def call_lost(
    lost: Downgrade,
    values: list[GoingIn] | None,
    answer: object,
    callee: object,
    arguments: Arguments | None = None,
) -> tuple[object, bool]:
    """A watched call's loss: the arguments the watch wrote, its answer, its callee, and its
    ``arguments`` besides. What the target gets, and whether a version stood for the call. Past
    the call's first starts the watch writes none, and its run, recorded only when a version is
    dropped on it, is written from the arguments as it was given them. When the receiver is not
    kept, or an argument or a changed list or dict of a call that changed one, the run has no
    values, which says the function was called and is not asked about. A call that changed one
    records its run whatever its answer."""
    held = arguments or Arguments()
    given = held.given
    # a changed list or dict with nothing written and nothing unkept is past the first starts
    known = values is not None or given is not None or bool(held.changed and held.unkept)
    if _LOSSES.sink is None or not (known or _unkept(lost, callee)):
        return answer, False

    def run(found: Callee | None) -> LossRun | None:
        kept = values
        if kept is None and given is not None:
            kept = all_written(given)
        # values that were not kept, none or a part of the call's, have no keyword to take
        if kept:
            kept = by_keyword(kept, held.keywords)
        changes = changes_of(kept, held.changed)
        if changes is None:
            kept, changes = None, ()
        return _run(lost, LossKind.CALL, tuple(kept or ()), _answered(answer, changes), found)

    return _heard(lost, held, answer, lambda: callee_of(callee), run)


def _unkept(lost: Downgrade, callee: object) -> bool:
    """Whether the site is among its first runs and the callee's receiver is not kept."""
    with contextlib.suppress(Exception):
        receivers = receivers_of(callee)
        return (
            _LOSSES.tried.get(lost.site, 0) < MOST_RUNS
            and bool(receivers)
            and written([], receivers[0]) is None
        )
    return False


def _heard(
    lost: Downgrade,
    arguments: Arguments,
    answer: object,
    callee: Callable[[], Callee | None],
    run: Callable[[Callee | None], LossRun | None],
) -> tuple[object, bool]:
    """A loss heard of a call of ``callee``, found once: what the target gets from the versions in
    use (`calls_in_use.answered`) and whether the version stood for the call, the run recorded
    by ``run`` when it gives one, and the version's drop after it."""
    found = functools.cache(_named(callee))
    got, drop, stood = answer, None, False
    if _LOSSES.versions:
        made = load_calls_in_use().answered(lost, found(), arguments, answer)
        got, drop, stood = made.got, made.drop, made.stood
    at = _record(lost, lambda: run(found()), past=drop is not None)
    sink = _LOSSES.sink
    if drop is not None and sink is not None:
        with contextlib.suppress(Exception):
            sink.append(dataclasses.replace(drop, run=at))
    return got, stood


def _record(lost: Downgrade, run: Callable[[], LossRun | None], *, past: bool) -> int | None:
    """Record a run of the site, when it is among its first runs, or ``past`` them as the run a
    version was dropped on, its name is the site's, no version is running, and its values are
    kept and fit: its position among the input's recorded runs of the site, else None."""
    sink = _LOSSES.sink
    with contextlib.suppress(Exception):
        site = lost.site
        if sink is None or in_use.USING.forming:
            return None
        if _LOSSES.names.setdefault(site, lost.name) != lost.name:
            return None
        tried = _LOSSES.tried.get(site, 0)
        if tried >= MOST_RUNS and not past:
            return None
        _LOSSES.tried[site] = tried + 1
        made = run()
        if made is None:
            return None
        counted = size(made)
        if _LOSSES.text + counted > MOST_TEXT:
            return None
        _LOSSES.text += counted
        sink.append(made)
        at = _LOSSES.kept.get(site, 0)
        _LOSSES.kept[site] = at + 1
        return at
    return None


def _run(
    lost: Downgrade,
    kind: LossKind,
    values: tuple[GoingIn, ...] | None,
    changed: tuple[Changed, ...] | None,
    callee: Callee | None = None,
) -> LossRun | None:
    """The run of the site, or None when its values or its answer are not kept."""
    if values is None or changed is None:
        return None
    return LossRun(lost.site, lost.name, kind, values, changed, callee)


def _answered(answer: object, changes: tuple[Changed, ...] = ()) -> tuple[Changed, ...] | None:
    """What a run changed: the answer's JSON text, under ``ANSWER``, then each argument it
    changed; None when the answer is not kept."""
    text = answer_text(answer, MOST_VALUE)
    return None if text is None else (Changed(ANSWER, text), *changes)


def callee_of(callee: object) -> Callee | None:
    """A watched call's callee by its module and qualified name, and a Python function's code's
    file and first line, read through Python's own types alone, so no code of the target's runs:
    a bound method's function, a function, a function or a method written in C, or a class;
    else the callee's own type's names."""
    target = callee.__func__ if _type(callee) is types.MethodType else callee  # pyrefly: ignore[missing-attribute]
    kind = _type(target)
    if kind is types.FunctionType or kind in DESCRIPTORS:
        return _named_by_identity(target)
    if issubclass(kind, types.BuiltinFunctionType):
        owner = target.__self__  # pyrefly: ignore[missing-attribute]
        module = target.__module__ or _type(owner).__module__  # pyrefly: ignore[missing-attribute]
        return Callee(str(module), str(target.__qualname__))  # pyrefly: ignore[missing-attribute]
    named = target if issubclass(kind, type) else kind
    return Callee(TYPE_MODULE(named), TYPE_QUALNAME(named))


@functools.lru_cache(maxsize=1024)
def _named_by_identity(target: object) -> Callee:
    """The callee of a function or of a method written in C a class holds, found once: each hashes
    by identity, so that no code of the target's runs to find it."""
    if _type(target) is types.FunctionType:
        code = target.__code__  # pyrefly: ignore[missing-attribute]
        module = target.__module__  # pyrefly: ignore[missing-attribute]
        qualname = target.__qualname__  # pyrefly: ignore[missing-attribute]
        return Callee(str(module), str(qualname), code.co_filename, code.co_firstlineno)
    owner = target.__objclass__  # pyrefly: ignore[missing-attribute]
    return Callee(TYPE_MODULE(owner), str(target.__qualname__))  # pyrefly: ignore[missing-attribute]


def size(run: LossRun) -> int:
    """What a run counts against `MOST_TEXT`: the characters of its file,
    its name, its kind, its call's name, its names, keywords and values and its callee's names,
    `RUN_COUNT` for the run and `VALUE_COUNT` for each value."""
    values = [(each.name, each.value) for each in run.going_in]
    values += [(each.name, each.value) for each in run.changed]
    counted = sum(len(name) + len(value) + VALUE_COUNT for name, value in values)
    counted += sum(len(each.keyword or "") for each in run.going_in)
    callee = run.callee
    named = 0 if callee is None else len(callee.module) + len(callee.qualname)
    named += 0 if callee is None or callee.file is None else len(callee.file) + 20
    fixed = RUN_COUNT + len(run.site.file) + len(run.name) + len(run.kind) + len(run.call or "")
    return fixed + counted + named
