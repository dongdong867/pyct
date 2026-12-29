"""Acceptance tests for print-an-input-with-many-forks-within-its-budget.

Each test spawns ``python -P -m pyct`` on the countdown loop, whose fork on each pass holds
the condition every pass before it built, and measures the run from launch to exit: its wall
time, its CPU time summed over pyct's process and every process it waited for, and the largest
peak memory among them. The budgets are shorter than the criteria's 20 seconds, so the suite
stays quick.

The criteria bound the wall time and the CPU time from launch, a second past the budget. The
tests hold both to ``ROOM`` past it (see ``tests.acceptance.timed``), since they check that the
budget stops the run, not how fast the machine is.
"""

import json
from pathlib import Path

import pytest

from tests.acceptance.harness import REPO_ROOT, forks_of, input_lines, summary_line
from tests.acceptance.timed import ROOM, Measured, measured

COUNTDOWN = "targets.loops.countdown::count_down"
COUNTDOWN_FILE = str(REPO_ROOT / "targets" / "loops" / "countdown.py")

# the line's budget of expression nodes, as the criteria write it
LINE_NODES = 100_000


def _measured(tmp_path: Path, seed: int, budget: str) -> Measured:
    """One run of the countdown loop from ``seed``, with ``budget`` seconds."""
    return measured(tmp_path, _countdown(seed, budget))


def _until_its_budget(tmp_path: Path, seed: int, budget: str) -> Measured:
    """One run from ``seed`` for bugs, past full coverage, so the budget ends it."""
    return measured(tmp_path, [*_countdown(seed, budget), "--goal", "bugs"])


def _countdown(seed: int, budget: str) -> list[str]:
    return [COUNTDOWN, "--args", json.dumps({"x": seed}), "--budget", budget]


def _nodes(expression: object) -> int:
    """Nodes as the line writes them: a list and each of its operands."""
    if not isinstance(expression, list):
        return 1
    return 1 + sum(_nodes(part) for part in expression[1:])


def _pass(i: int) -> object:
    """The countdown's fork on pass i: `x - 1 - ... - 1 > 0`, i subtractions."""
    value: object = "x"
    for _ in range(i):
        value = ["-", value, 1]
    return [">", value, 0]


@pytest.fixture(scope="module")
def ten_thousand_passes(tmp_path_factory: pytest.TempPathFactory) -> Measured:
    """A run of a 10,000-pass seed, which two criteria read."""
    return _until_its_budget(tmp_path_factory.mktemp("ten_thousand"), 10_000, "4")


@pytest.mark.xdist_group("ten-thousand-passes")
# print-an-input-with-many-forks-within-its-budget-ends-a-long-loop-within-a-second
def test_a_long_loop_ends_soon_after_its_budget(ten_thousand_passes: Measured) -> None:
    run = ten_thousand_passes

    assert run.returncode == 0, run.stderr[-2000:]
    assert summary_line(run.stdout)["stopped"] == "budget spent"
    assert run.wall < 4 + ROOM, run.wall
    assert run.cpu < 4 + ROOM, run.cpu
    assert run.peak_bytes <= 400 * 1024 * 1024, run.peak_bytes
    forks = forks_of(input_lines(run.stdout)[0])
    places = {(fork["file"], fork["line"], fork["col"]) for fork in forks}
    assert len(forks) == 10_001
    assert places == {(COUNTDOWN_FILE, 2, 10)}


# print-an-input-with-many-forks-within-its-budget-runs-more-inputs-at-two-thousand-passes
def test_two_thousand_passes_end_soon_after_the_budget(tmp_path: Path) -> None:
    run = _until_its_budget(tmp_path, 2_000, "3")

    assert run.returncode == 0, run.stderr[-2000:]
    assert summary_line(run.stdout)["stopped"] == "budget spent"
    assert run.wall < 3 + ROOM, run.wall
    assert run.cpu < 3 + ROOM, run.cpu
    assert run.peak_bytes <= 300 * 1024 * 1024, run.peak_bytes


# print-an-input-with-many-forks-within-its-budget-keeps-a-short-line-as-it-was
def test_a_line_within_its_budget_prints_as_it_did(tmp_path: Path) -> None:
    run = _measured(tmp_path, 300, "2")

    assert run.returncode == 0, run.stderr[-2000:]
    # the 301 forks hold 91,203 nodes, within the line's budget, so each prints whole, as it
    # printed before the line had a budget
    forks = forks_of(input_lines(run.stdout)[0])
    assert [fork["expression"] for fork in forks] == [_pass(i) for i in range(301)]
    assert sum(_nodes(fork["expression"]) for fork in forks) == 91_203
    seed_trace = run.stderr.split("\nsolver ", 1)[0].splitlines()
    fork_lines = [line for line in seed_trace if line.startswith("fork ")]
    site = f"fork {COUNTDOWN_FILE}:2:10  "
    assert fork_lines == [
        f"{site}x{' - 1' * i} > 0  {'taken' if i < 300 else 'not taken'}" for i in range(301)
    ]
    after = seed_trace[seed_trace.index(fork_lines[-1]) + 1]
    assert after.startswith("covered "), after


# in one group with the other test that reads its fixture's run, so one worker makes it once
@pytest.mark.xdist_group("ten-thousand-passes")
# print-an-input-with-many-forks-within-its-budget-cuts-forks-past-the-line-budget
def test_forks_past_the_line_budget_print_one_cut_part_each(
    ten_thousand_passes: Measured,
) -> None:
    run = ten_thousand_passes
    forks = forks_of(input_lines(run.stdout)[0])

    kept = [fork["expression"] for fork in forks[:315]]
    assert kept == [_pass(i) for i in range(315)]
    assert sum(_nodes(expression) for expression in kept) == 99_855
    cut = [fork["expression"] for fork in forks[315:]]
    assert all(
        expression in (["...", 2 * i + 3], ["...", None])
        for i, expression in enumerate(cut, start=315)
    )
    trace = run.stderr.split("\nsolver ", 1)[0].splitlines()
    fork_lines = [line for line in trace if line.startswith("fork ")]
    site = f"fork {COUNTDOWN_FILE}:2:10  "
    assert fork_lines[315] == f"{site}...({2 * 315 + 3} nodes)  taken"
    assert fork_lines[-1] == f"{site}...({2 * 10_000 + 3} nodes)  not taken"
    after = trace[trace.index(fork_lines[-1]) + 1]
    assert after == (
        f"cut the expressions of 9686 forks, from position 315 on, past the line's "
        f"{LINE_NODES:,} nodes"
    )


# print-an-input-with-many-forks-within-its-budget-ends-a-seed-stopped-at-its-deadline
def test_a_seed_stopped_at_its_deadline_ends_soon_after(tmp_path: Path) -> None:
    # a longer budget would let a fast machine reach the most forks pyct keeps for one input
    run = _until_its_budget(tmp_path, 100_000_000, "1")

    assert run.returncode == 0, run.stderr[-2000:]
    assert run.wall < 1 + ROOM, run.wall
    # pyct's process reads the input's facts while the input runs its one second, so the two
    # processes' CPU time can pass the wall time by up to the budget
    assert run.cpu < 1 + 1 + ROOM, run.cpu
    seed = input_lines(run.stdout)[0]
    assert seed["failure"] == {"kind": "timeout", "detail": "deadline passed"}
    fork_lines = [line for line in run.stderr.splitlines() if line.startswith("fork ")]
    assert len(forks_of(seed)) == len(fork_lines) > 1_000
    assert run.stderr.splitlines()[-1] == "stopped: budget spent"
    assert run.peak_bytes <= 400 * 1024 * 1024, run.peak_bytes
