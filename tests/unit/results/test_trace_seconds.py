"""The trace says how long each ask took, sums the seconds by answer, and names the lines each
input covered first."""

import dataclasses

from pyct.core.foundation.branch import Site
from pyct.results.record import (
    Aim,
    InputRecord,
    Miss,
    MissWhy,
    SolverCounts,
    SolverSeconds,
    SolverTally,
    Source,
    Stop,
    StopKind,
)
from pyct.results.trace import render_miss, render_stop, render_trace
from tests.unit.results.test_trace import COVERAGE, stopped_with


def test_render_miss_ends_on_the_seconds_its_ask_took() -> None:
    miss = Miss(site=Site(file="m.py", line=5, col=7), why=MissWhy.UNSAT, solver_seconds=1.23456)

    assert render_miss(miss) == "missed m.py:5:7 unsat after 1.235 s\n"


def test_render_trace_says_how_long_a_solver_input_s_ask_took_after_its_aim() -> None:
    aim = Aim(site=Site(file="m.py", line=5, col=7), position=0)
    record = InputRecord(
        args={"x": 2},
        forks=(),
        covered_lines=frozenset({6}),
        source=Source.SOLVER,
        aim=aim,
        solver_seconds=0.0126,
    )

    lines = render_trace(record, COVERAGE).splitlines()

    assert lines[1:3] == ["aim m.py:5:7 at position 0", "asked in 0.013 s"]


def test_render_trace_names_the_lines_an_input_covered_first_after_its_covered_line() -> None:
    first = InputRecord(
        args={"x": 1},
        forks=(),
        covered_lines=frozenset({5, 6}),
        first_covered={"m.py": frozenset({6, 5}), "n.py": frozenset()},
    )
    none = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset({5}))

    lines = render_trace(first, COVERAGE).splitlines()

    at = lines.index("covered 2 of 7 lines in m.py")
    assert lines[at + 1] == "first covered 5, 6 in m.py"
    assert not any(
        line.startswith("first covered") for line in render_trace(none, COVERAGE).splitlines()
    )


def test_render_stop_sums_the_seconds_of_the_asks_after_the_counts() -> None:
    miss = Miss(site=Site(file="m.py", line=5, col=7), why=MissWhy.TIMEOUT, solver_seconds=10.0005)

    lines = render_stop(stopped_with(Stop(kind=StopKind.NO_FORK), miss)).splitlines()

    assert lines[2] == "solver seconds: 0.000 sat, 0.000 unsat, 0.000 unknown, 10.001 timeout"


# Given a run whose rewrite tries made 4 solves, all ending in a timeout
# When the run's end is rendered
# Then the two summary lines come after the solver seconds and before the uncovered lines
def test_render_stop_writes_the_summary_solves_after_the_solver_seconds() -> None:
    tally = SolverTally(
        counts=SolverCounts(sat=0, unsat=0, unknown=0, timeout=4),
        seconds=SolverSeconds(sat=0.0, unsat=0.0, unknown=0.0, timeout=3.6254),
    )
    result = dataclasses.replace(stopped_with(Stop(kind=StopKind.NO_FORK)), rewrite_solves=tally)

    lines = render_stop(result).splitlines()

    assert lines[1:5] == [
        "solver: 0 sat, 0 unsat, 0 unknown, 0 timeout",
        "solver seconds: 0.000 sat, 0.000 unsat, 0.000 unknown, 0.000 timeout",
        "summary solves: 0 sat, 0 unsat, 0 unknown, 4 timeout",
        "summary solve seconds: 0.000 sat, 0.000 unsat, 0.000 unknown, 3.625 timeout",
    ]
    assert lines[5].startswith("uncovered ")
