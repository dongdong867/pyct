"""A version's two checks, which it runs through before it is kept.

The version runs only in a child forked from pyct's process
(`pyct.run.model_runs`). First, in one child, on every recorded call in
plain Python, called on the call's values going in, the receiver first and
constants included, each keyword argument by its name: its answer's JSON text must be the one
recorded, a tuple's written as a JSON array, which the child compares, so
that its answer stays small, and then the JSON text of each list or dict the call changed, which
the version changes in place. Then, in a second child, on the latest recorded
call with the values that were tracked bound as leaves and the others plain:
its answer, an item of its tuple or list answer, or an item of a list or dict it changed, must
come back tracked, or it must have forked on a tracked value. Each call of the version is held to
``VERSION_SECONDS`` by the time check pyct writes into it (`pyct.run.version_form`), and each
child ends within ``CHECK_SECONDS``, or at the run's deadline when that comes first.

For a call that answered None or an object (``AskedRun.call``), the first check is the same, the
recorded answer being None or True, and the second asks only that the version fork on a tracked
value in one of the recorded calls: it runs on each different one, latest first, a child each,
until one forks.
"""

from __future__ import annotations

import json
import math
import reprlib
import time
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pyct.core.entry.changed_arguments import argument_number
from pyct.core.entry.in_use import (
    ANSWER,
    VersionTimeLimitError,
    answer_items,
    as_passed,
    changed_items,
)
from pyct.core.entry.plain_copy import SCALARS
from pyct.core.entry.plain_json import answer_text
from pyct.core.foundation.branch import Changed, GoingIn
from pyct.results.failure import FailureKind
from pyct.run.model_runs import CANNOT_FORK, CannotFork, ModelCall, ModelRun, run_model
from pyct.run.process import InputStartError
from pyct.run.version_form import FOLLOW, PAST, RUNS, TICK, TRACKED, VersionClock

# the seconds each check's child may take at most
CHECK_SECONDS = 2.0
# why a check did not finish: the run's deadline ended its child before the check's limit did
BUDGET_RAN_OUT = "the run's budget ran out"
# the answers a version of a call that answered None or an object gives, as JSON text, and each
# in plain words
NONE_ANSWER, OBJECT_ANSWER = "null", "true"
_EITHER = {NONE_ANSWER: "None", OBJECT_ANSWER: "an object"}
# why such a version is refused when it forks on a tracked value in none of the recorded calls
READS_NOTHING = "it reads nothing pyct tracks: it forks on no tracked value in the recorded calls"


@dataclass(frozen=True)
class AskedRun:
    """A recorded call of a function as its checks see it: each value going in, by its position,
    a method's receiver first, and what the call changed, the answer under ``answer`` and each
    list or dict it changed under the name of its value going in. For a call that answered None
    or an object, ``call`` is its name, the values going in are those of the name's ``_``, and
    the answer is ``NONE_ANSWER`` or ``OBJECT_ANSWER``."""

    going_in: tuple[GoingIn, ...]
    changed: tuple[Changed, ...]
    call: str | None = None

    @property
    def answer(self) -> str:
        """The JSON text of the call's recorded answer."""
        return next(each.value for each in self.changed if each.name == ANSWER)

    @property
    def keywords(self) -> tuple[str, ...]:
        """The names of the arguments the call passed by keyword, its last values going in."""
        return tuple(each.keyword for each in self.going_in if each.keyword is not None)

    @property
    def arguments(self) -> tuple[Changed, ...]:
        """The arguments the call changed, each with its name and its JSON text after the call."""
        return tuple(each for each in self.changed if each.name != ANSWER)


@dataclass(frozen=True)
class CompleteRun:
    """A recorded call of a function, and the input that recorded it, numbered in the run from
    1."""

    number: int
    run: AskedRun


@dataclass(frozen=True)
class Ended:
    """A check that could not run, and why: no child could fork or start, or the run's deadline,
    which came before the check's own limit, ended its child."""

    reason: str


def check_version(
    code: types.CodeType, runs: Sequence[CompleteRun], name: str, until: float | None
) -> str | Ended | None:
    """None when the version gives the recorded answer of every run, then an answer pyct tracks
    on the latest, or, for a call that answered None or an object, forks on a tracked value in
    one of them; else why it is refused, each call written with ``name``, or why a check could
    not run."""
    failed = _past(code, runs, name, until)
    if failed is not None:
        return failed
    if runs[-1].run.call is not None:
        return _forks(code, runs, name, until)
    return _followed(code, runs[-1].run, name, until)


def written_call(name: str, going_in: Sequence[GoingIn]) -> str:
    """A recorded call as Python writes it, such as ``bin(5)``, each value by ``written_value``
    and each keyword argument after its name, such as ``maxsplit=1``."""
    return f"{name}({', '.join(map(_written_argument, going_in))})"


def answered_as(run: AskedRun) -> str:
    """A recorded call's answer in a line: as Python writes it, or ``None`` or ``an object`` for
    a call that answered one of those."""
    return written_value(run.answer) if run.call is None else _EITHER[run.answer]


def _recorded_call(name: str, run: AskedRun) -> str:
    """A recorded call in a line: ``bin(5)``, or ``re.match('a+b', _) with ('aab')``."""
    if run.call is None:
        return written_call(name, run.going_in)
    return f"{run.call} with {written_call('', run.going_in)}"


def written_value(text: str) -> str:
    """A recorded value's JSON text as Python writes the value, cut by ``reprlib``."""
    return reprlib.repr(json.loads(text))


def _written_argument(going_in: GoingIn) -> str:
    value = written_value(going_in.value)
    return value if going_in.keyword is None else f"{going_in.keyword}={value}"


def _past(
    code: types.CodeType, runs: Sequence[CompleteRun], name: str, until: float | None
) -> str | Ended | None:
    """The version on every run in one child, in plain Python, which compares each answer it
    gives and each list or dict it changes to the ones recorded: the first call it got wrong, or
    how the child failed."""
    clock = VersionClock()
    names = {"math": math, TICK: clock, RUNS: _runner([_case(each.run) for each in runs], clock)}
    ran = _child(ModelCall(code, PAST, {}, names), until)
    if not isinstance(ran, ModelRun):
        return ran
    answer = _answer(ran, "on the recorded calls")
    if isinstance(answer, str):
        return answer
    if "at" not in answer:
        return None
    return _disagreement(answer, runs[answer["at"]].run, name)


def _disagreement(answer: dict[str, Any], run: AskedRun, name: str) -> str:
    """Why the version is refused on the run it got wrong, as its child's answer says: it ran
    past its time limit, raised, gave another answer or changed an argument another way."""
    call = _recorded_call(name, run)
    if "late" in answer:
        return f"ran past its time limit on {call}"
    if "argument" in answer:
        return _changed_another_way(call, answer, run)
    was = answered_as(run)
    if "raised" in answer:
        return f"{call} was {was}, the version raised {answer['raised']}"
    gave = answer["gave"]
    if run.call is not None and gave not in ("None", "True"):
        gave = f"{gave}, which is neither None nor True"
    return f"{call} was {was}, the version gave {gave}"


def _changed_another_way(call: str, answer: dict[str, Any], run: AskedRun) -> str:
    """The call, the argument by its number in a line, the list or dict the call changed it to
    and the version's."""
    index = answer["argument"]
    recorded = next(each for each in run.arguments if each.name == run.going_in[index].name)
    return (
        f"{call} changed argument {argument_number(index)} to {written_value(recorded.value)}, "
        f"the version changed it to {answer['changed']}"
    )


def _followed(
    code: types.CodeType, latest: AskedRun, name: str, until: float | None
) -> str | Ended | None:
    """The version on the latest run in a second child, its tracked values bound as leaves: why
    its answer is not tracked, or how it failed."""
    ran = _on_leaves(code, latest, name, until)
    if not isinstance(ran, ModelRun):
        return ran
    call = written_call(name, latest.going_in)
    answer = _answer(ran, f"on {call}")
    if isinstance(answer, str):
        return answer
    # a fork on a tracked value means the version read it, though its answer on this path is a
    # constant, as bin's on 0
    if answer["tracked"] or ran.result.branches:
        return None
    # pyct's own driver hands the version's plain answer back, which the watch records too
    downgrades = list(
        dict.fromkeys(
            each.name
            for each in ran.result.downgrades
            if each.name != TRACKED and not each.not_plain
        )
    )
    if downgrades:
        return f"pyct does not follow {', '.join(downgrades)} on {call}"
    return f"its answer on {call} is not tracked"


def _forks(
    code: types.CodeType, runs: Sequence[CompleteRun], name: str, until: float | None
) -> str | Ended | None:
    """The version of a call that answered None or an object on each different recorded call,
    latest first, until it forks on a tracked value: why it forks on none, or how it failed."""
    seen: set[tuple[GoingIn, ...]] = set()
    for each in reversed(runs):
        run = each.run
        if run.going_in in seen:
            continue
        seen.add(run.going_in)
        ran = _on_leaves(code, run, name, until)
        if not isinstance(ran, ModelRun):
            return ran
        answer = _answer(ran, f"on {_recorded_call(name, run)}")
        if isinstance(answer, str):
            return answer
        if ran.result.branches:
            return None
    return READS_NOTHING


def _on_leaves(
    code: types.CodeType, run: AskedRun, name: str, until: float | None
) -> ModelRun | str | Ended:
    """The version on one recorded call in a child, its tracked values bound as leaves: what the
    child gave, or that it ran past its time limit, or why it did not run."""
    clock = VersionClock()
    leaves = {each.name: json.loads(each.value) for each in run.going_in if each.tracked}
    names = {"math": math, TICK: clock, TRACKED: _tracker(run, clock)}
    ended = (VersionTimeLimitError,)
    ran = _child(ModelCall(code, FOLLOW, leaves, names, ends=ended), until)
    if isinstance(ran, ModelRun) and ran.ended is not None:
        return f"ran past its time limit on {_recorded_call(name, run)}"
    return ran


def _case(run: AskedRun) -> _Case:
    """The run's values going in, by position, read from their JSON text, with the recorded answer
    and each changed argument by its position."""
    names = [each.name for each in run.going_in]
    arguments = [(names.index(each.name), each.value) for each in run.arguments]
    values = [json.loads(each.value) for each in run.going_in]
    return _Case(values, run.keywords, run.answer, arguments)


def _child(call: ModelCall, until: float | None) -> ModelRun | Ended:
    """The call run in a child forked from pyct's process, within ``CHECK_SECONDS`` or by
    ``until``, whichever comes first; or why it did not run, or did not finish by ``until``."""
    end = time.monotonic() + CHECK_SECONDS
    by_budget = until is not None and until < end
    try:
        ran = run_model(call, min(end, until) if until is not None else end)
    except InputStartError as error:
        return Ended(f"cannot start a child: {error}")
    if isinstance(ran, CannotFork):
        return Ended(CANNOT_FORK)
    failure = ran.result.failure
    if by_budget and failure is not None and failure.kind is FailureKind.TIMEOUT:
        return Ended(BUDGET_RAN_OUT)
    return ran


def _answer(ran: ModelRun, where: str) -> dict[str, Any] | str:
    """The child's answer, or why it gave none: the version raised or did not finish ``where``
    it ran, or gave an answer pyct could not read back."""
    failure = ran.result.failure
    if failure is not None:
        verb = "raised" if failure.kind is FailureKind.TARGET_RAISED else "did not finish"
        return f"it {verb} {where}: {failure.detail}"
    if ran.answer is None:
        return f"its answer could not be read back: {ran.unencoded}"
    answer = json.loads(ran.answer)
    assert isinstance(answer, dict)
    return answer


@dataclass(frozen=True)
class _Case:
    """A recorded call as the past-run check's child runs it: the values going in, the names of
    those passed by keyword, the answer's JSON text, and each changed argument's position among
    the values with its JSON text."""

    values: list[object]
    keywords: tuple[str, ...]
    answer: str
    arguments: list[tuple[int, str]]


def _runner(cases: list[_Case], clock: VersionClock) -> Callable[[Callable[..., Any]], object]:
    """What the past-run check's child calls with the version: on each run's values in turn, its
    answer's JSON text compared to the recorded one, then the JSON text of each argument it
    changed in place. Its answer stays small: the count of runs that matched, or the place of the
    first that did not with what the version gave or changed the argument to, the type of what it
    raised, or that it ran past its time limit."""

    def run(version: Callable[..., Any]) -> object:
        for at, case in enumerate(cases):
            positional, named = as_passed(case.values, case.keywords)
            clock.start()
            try:
                got = version(*positional, **named)
            except VersionTimeLimitError:
                return {"at": at, "late": True}
            except Exception as error:  # noqa: BLE001 - the version's raise ends its check
                return {"at": at, "raised": type(error).__name__}
            if answer_text(got) != case.answer:
                return {"at": at, "gave": reprlib.repr(got)}
            for index, was in case.arguments:
                if answer_text(case.values[index]) != was:
                    return {
                        "at": at,
                        "argument": index,
                        "changed": reprlib.repr(case.values[index]),
                    }
        return {"matched": len(cases)}

    return run


def _tracker(
    latest: AskedRun, clock: VersionClock
) -> Callable[[Callable[..., Any], Mapping[str, object]], object]:
    """What the tracked check's child calls with the version and its leaves: whether the answer
    it gives on the values going in, the leaves in place of the tracked ones, an item of its
    tuple or list answer, or an item of a list or dict it changed, is tracked."""
    plain = {each.name: json.loads(each.value) for each in latest.going_in if not each.tracked}
    order = [each.name for each in latest.going_in]
    changed = [each.name for each in latest.arguments]

    def tracked(version: Callable[..., Any], leaves: Mapping[str, object]) -> object:
        values = {**plain, **leaves}
        positional, named = as_passed([values[name] for name in order], latest.keywords)
        clock.start()
        got = version(*positional, **named)
        items = [got, *answer_items(got)]
        for name in changed:
            items.extend(changed_items(values[name]))
        return {"tracked": any(type(each) in SCALARS for each in items)}

    return tracked
