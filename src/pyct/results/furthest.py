"""The way to one missed line, and the input that got furthest along it: what a guess ask sends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pyct.core.foundation.branch import Site
from pyct.results.blocks import StepKind
from pyct.results.causes import Condition
from pyct.results.record import InputRecord, called_files, walked_in
from pyct.results.why import Along, Run, along

# the most conditions a way holds; the ones nearest the line are kept
MOST_CONDITIONS = 30


@dataclass(frozen=True)
class Way:
    """The conditions on a missed line's way, each with the side the line needs, in the order a
    run meets them, and the number from 1 of the input that got furthest along it.

    ``furthest`` is None when no input passed a node on the way, or when the stop came first.
    """

    conditions: tuple[Condition, ...] = ()
    furthest: int | None = None


def way_to(file: str, line: int, records: Sequence[InputRecord], stop_at: float | None) -> Way:
    """The way to ``line`` of ``file`` as the inputs that ran show it, its raising steps left out.

    ``stop_at`` is the monotonic instant past which no more of it is worked
    out, or None to work it all out, as for ``why_uncovered``.
    """
    [way] = ways_to(((file, line),), records, stop_at)
    return way


def ways_to(
    places: Sequence[tuple[str, int]], records: Sequence[InputRecord], stop_at: float | None
) -> tuple[Way, ...]:
    """The way to each line of ``places``, a file and a line each, as ``way_to`` gives it, each
    file read once for them all, a line of another file of the target's package by the lines
    the inputs ran there (``walked_in``)."""
    called = called_files(records)
    by_file: dict[str, list[int]] = {}
    for file, line in places:
        by_file.setdefault(file, []).append(line)
    found = {
        (file, line): each
        for file, lines in by_file.items()
        for line, each in zip(
            lines, _along(file, lines, records, file in called, stop_at), strict=True
        )
    }
    return tuple(_way(file, found[file, line]) for file, line in places)


def _along(
    file: str,
    lines: Sequence[int],
    records: Sequence[InputRecord],
    in_callee: bool,
    stop_at: float | None,
) -> tuple[Along, ...]:
    """How far the inputs got along the way to each of ``lines`` of ``file``, each input's lines
    read in that file as ``walked_in`` reads them."""
    run = Run(walked_in(records, file, in_callee), {}, stop_at=stop_at)
    return along(file, lines, run)


def _way(file: str, found: Along) -> Way:
    conditions = [
        Condition(Site(file=file, line=step.line, col=step.col), step.side)
        for step in found.steps
        if step.kind is StepKind.CONDITION and not step.raising
    ]
    return Way(tuple(conditions[-MOST_CONDITIONS:]), found.furthest)
