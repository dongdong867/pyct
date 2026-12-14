"""A version's two checks, which it runs through before it is kept.

The version runs only in a child forked from pyct's process
(`pyct.run.model_runs`). First, in one child, on every recorded call in
plain Python, called by position on the call's values going in, the receiver
first and constants included: its answer's JSON text must be the one
recorded, a tuple's written as a JSON array, which the child compares, so
that its answer stays small. Then, in a second child, on the latest recorded
call with the values that were tracked bound as leaves and the others plain:
its answer, or an item of its tuple or list answer, must come back tracked,
or it must have forked on a tracked value. Each call of the version is held to
``VERSION_SECONDS`` by the time check pyct writes into it (`pyct.run.version_form`), and each
child ends within ``CHECK_SECONDS``, or at the run's deadline when that comes first.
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

from pyct.core.entry.in_use import ANSWER, VersionTimeLimitError, answer_items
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


@dataclass(frozen=True)
class AskedRun:
    """A recorded call of a function as its checks see it: each value going in, by its position,
    a method's receiver first, and what the call changed, the answer under ``answer`` and each
    list or dict it changed under the name of its value going in."""

    going_in: tuple[GoingIn, ...]
    changed: tuple[Changed, ...]

    @property
    def answer(self) -> str:
        """The JSON text of the call's recorded answer."""
        return next(each.value for each in self.changed if each.name == ANSWER)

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
    on the latest; else why it is refused, each call written by ``written_call`` with ``name``, or
    why a check could not run."""
    failed = _past(code, runs, name, until)
    if failed is not None:
        return failed
    return _followed(code, runs[-1].run, name, until)


def written_call(name: str, going_in: Sequence[GoingIn]) -> str:
    """A recorded call as Python writes it, such as ``bin(5)``, each value by ``written_value``."""
    return f"{name}({', '.join(written_value(each.value) for each in going_in)})"


def written_value(text: str) -> str:
    """A recorded value's JSON text as Python writes the value, cut by ``reprlib``."""
    return reprlib.repr(json.loads(text))


def _past(
    code: types.CodeType, runs: Sequence[CompleteRun], name: str, until: float | None
) -> str | Ended | None:
    """The version on every run in one child, in plain Python, which compares each answer it
    gives to the one recorded: the first call it got wrong, or how the child failed."""
    clock = VersionClock()
    cases = [(_values(each.run), each.run.answer) for each in runs]
    names = {"math": math, TICK: clock, RUNS: _runner(cases, clock)}
    ran = _child(ModelCall(code, PAST, {}, names), until)
    if not isinstance(ran, ModelRun):
        return ran
    answer = _answer(ran, "on the recorded calls")
    if isinstance(answer, str):
        return answer
    if "at" not in answer:
        return None
    run = runs[answer["at"]].run
    call = written_call(name, run.going_in)
    if "late" in answer:
        return f"ran past its time limit on {call}"
    was = written_value(run.answer)
    if "raised" in answer:
        return f"{call} was {was}, the version raised {answer['raised']}"
    return f"{call} was {was}, the version gave {answer['gave']}"


def _followed(
    code: types.CodeType, latest: AskedRun, name: str, until: float | None
) -> str | Ended | None:
    """The version on the latest run in a second child, its tracked values bound as leaves: why
    its answer is not tracked, or how it failed."""
    clock = VersionClock()
    leaves = {each.name: json.loads(each.value) for each in latest.going_in if each.tracked}
    names = {"math": math, TICK: clock, TRACKED: _tracker(latest.going_in, clock)}
    call = written_call(name, latest.going_in)
    ended = (VersionTimeLimitError,)
    ran = _child(ModelCall(code, FOLLOW, leaves, names, ends=ended), until)
    if not isinstance(ran, ModelRun):
        return ran
    if ran.ended is not None:
        return f"ran past its time limit on {call}"
    answer = _answer(ran, f"on {call}")
    if isinstance(answer, str):
        return answer
    # a fork on a tracked value means the version read it, though its answer on this path is a
    # constant, as bin's on 0
    if answer["tracked"] or ran.result.branches:
        return None
    # pyct's own driver hands the version's plain answer back, which the watch records too
    downgrades = list(
        dict.fromkeys(each.name for each in ran.result.downgrades if each.name != TRACKED)
    )
    if downgrades:
        return f"pyct does not follow {', '.join(downgrades)} on {call}"
    return f"its answer on {call} is not tracked"


def _values(run: AskedRun) -> list[object]:
    """The run's values going in, by position, read from their JSON text."""
    return [json.loads(each.value) for each in run.going_in]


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


def _runner(
    cases: list[tuple[list[object], str]], clock: VersionClock
) -> Callable[[Callable[..., Any]], object]:
    """What the past-run check's child calls with the version: on each run's values in turn, its
    answer's JSON text compared to the recorded one. Its answer stays small: the count of runs
    that matched, or the place of the first that did not with what the version gave, the type of
    what it raised, or that it ran past its time limit."""

    def run(version: Callable[..., Any]) -> object:
        for at, (values, was) in enumerate(cases):
            clock.start()
            try:
                got = version(*values)
            except VersionTimeLimitError:
                return {"at": at, "late": True}
            except Exception as error:  # noqa: BLE001 - the version's raise ends its check
                return {"at": at, "raised": type(error).__name__}
            if answer_text(got) != was:
                return {"at": at, "gave": reprlib.repr(got)}
        return {"matched": len(cases)}

    return run


def _tracker(
    going_in: Sequence[GoingIn], clock: VersionClock
) -> Callable[[Callable[..., Any], Mapping[str, object]], object]:
    """What the tracked check's child calls with the version and its leaves: whether the answer
    it gives on the values going in, the leaves in place of the tracked ones, or an item of its
    tuple or list answer, is tracked."""
    plain = {each.name: json.loads(each.value) for each in going_in if not each.tracked}
    order = [each.name for each in going_in]

    def tracked(version: Callable[..., Any], leaves: Mapping[str, object]) -> object:
        values = {**plain, **leaves}
        clock.start()
        got = version(*(values[name] for name in order))
        items = [got, *answer_items(got)]
        return {"tracked": any(type(each) in SCALARS for each in items)}

    return tracked
