"""The calls a summaries request shows of a called function's recorded runs.

A request shows up to ``SHOWN_RUNS`` of them, those whose values going in
differ first. When the runs hold two or more different values going in, it
holds back each run whose values going in are those of one run, the latest
whose answer no run with other values going in has, else the latest, so
that the check, which runs on every recorded run, runs on values the model
did not see (``_held_back``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pyct.run.version_checks import AskedRun, CompleteRun

# the recorded runs a request shows at most
SHOWN_RUNS = 10


def shown_runs(runs: Sequence[CompleteRun]) -> tuple[AskedRun, ...]:
    """Up to ``SHOWN_RUNS`` of the runs, but those held back: those whose values going in differ
    from every earlier one's, then those whose answer differs, then the rest, each group in run
    order."""
    every = [each.run for each in runs]
    held = _held_back(every)
    left = [at for at, run in enumerate(every) if _going_in(run) != held]
    picked: list[int] = []
    parts: tuple[Callable[[AskedRun], object], ...] = (_going_in, _answer)
    for part in parts:
        seen = {part(every[at]) for at in picked}
        for at in left:
            if at not in picked and part(every[at]) not in seen:
                seen.add(part(every[at]))
                picked.append(at)
    picked += [at for at in left if at not in picked]
    return tuple(every[at] for at in picked[:SHOWN_RUNS])


# a run's values going in, each with the keyword it was passed by
type _GoingInValues = tuple[tuple[str | None, str], ...]


def _held_back(every: list[AskedRun]) -> _GoingInValues | None:
    """The values going in of the runs a request holds back; None when every run has the same
    values going in. The run picked is the latest whose answer no run with other values going in
    has, else the latest."""
    if len({_going_in(run) for run in every}) < 2:
        return None
    going_in_of: dict[str, set[_GoingInValues]] = {}
    for run in every:
        going_in_of.setdefault(_answer(run), set()).add(_going_in(run))
    latest = list(reversed(every))
    alone = (run for run in latest if going_in_of[_answer(run)] == {_going_in(run)})
    return _going_in(next(alone, latest[0]))


def not_shown(runs: Sequence[CompleteRun], shown: Sequence[AskedRun]) -> int:
    """The runs whose values going in no run of ``shown`` has."""
    seen = {_going_in(each) for each in shown}
    return sum(_going_in(each.run) not in seen for each in runs)


def _going_in(run: AskedRun) -> _GoingInValues:
    return tuple((each.keyword, each.value) for each in run.going_in)


def _answer(run: AskedRun) -> str:
    return run.answer
