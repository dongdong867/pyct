"""Acceptance tests for the solves a rewrite's tries make: each counts in a tally of its own,
beside the passes' asks, and a run whose tries never reach the solver has none."""

import dataclasses
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from pyct.results.record import SolverCounts
from pyct.run import loop as loop_module
from pyct.run import rewrites as rewrites_module
from pyct.solver.answer import Answer
from tests.acceptance.llm_rewrites import (
    FIXED_STANDS,
    SHORT,
    FakeRewrites,
    one_thread,  # noqa: F401
    run_rewrites,
)
from tests.acceptance.llm_stub import Stub, llm_run

TEXT = "targets.rewrites.text::exponent"
COUNTED = "targets.rewrites.counted::exponent"
NAMES = ("sat", "unsat", "unknown", "timeout")

type Seen = list[tuple[str, float]]


def total(counts: SolverCounts) -> int:
    return sum(dataclasses.astuple(counts))


@pytest.fixture
def seen_solves(monkeypatch: pytest.MonkeyPatch) -> Seen:
    """Each solve of the run, by the answer's name and its seconds; ``pyct.run.loop.solve`` is
    the one place pyct calls cvc5."""
    seen: Seen = []
    real: Callable[..., Answer] = loop_module.solve

    def wrapped(*args: object, **kwargs: object) -> Answer:
        started = time.monotonic()
        answer = real(*args, **kwargs)
        seen.append((type(answer).__name__.lower(), time.monotonic() - started))
        return answer

    monkeypatch.setattr(loop_module, "solve", wrapped)
    return seen


# Given `float(s) == 1e-30`, which cvc5 runs out of its limit on, and a rewrite that is the
# same expression
# When each of the rewrite's tries asks the solver alone
# Then each timeout counts in the rewrite tally, with its seconds, and in the passes' tally none
def test_each_solve_a_rewrite_s_tries_make_counts_in_its_own_tally(seen_solves: Seen) -> None:
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites(["float(s) == 1e-30"]))

    tally = ran.result.rewrite_solves
    assert tally is not None
    passes = ran.result.solver
    assert passes == SolverCounts(sat=1, unsat=0, unknown=0, timeout=1)
    for name in NAMES:
        recorded = sum(1 for answer, _ in seen_solves if answer == name)
        assert getattr(tally.counts, name) == recorded - getattr(passes, name)
    assert tally.counts.timeout > 0
    timeouts = sum(seconds for answer, seconds in seen_solves if answer == "timeout")
    expected = timeouts - ran.result.solver_seconds.timeout
    # the two clocks differ by little on each solve, and a solve left out, or counted twice,
    # moves the tally by its whole limit
    assert abs(tally.seconds.timeout - expected) < SHORT.solver_timeout.seconds / 2


# Given a rewrite the solver answers
# When its first solve is sat and the check of the input it gives asks for another
# Then the sat and the check's unsat count in the rewrite tally, and the two tallies hold every
# solve the run made
def test_a_rewrite_s_sat_solve_and_its_check_count_in_its_own_tally(seen_solves: Seen) -> None:
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites(['s == "1e-30"', FIXED_STANDS]))

    tally = ran.result.rewrite_solves
    assert tally is not None
    assert tally.counts == SolverCounts(sat=1, unsat=1, unknown=0, timeout=0)
    assert total(tally.counts) + total(ran.result.solver) == len(seen_solves)


# Given a kept rewrite that stands in for its condition in a later pass
# When the pass asks with it
# Then the ask counts among the passes' asks only
def test_a_kept_rewrite_s_ask_in_a_later_pass_counts_only_among_the_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers: Counter[str] = Counter()
    real = rewrites_module._Around.ask

    def counted(self: rewrites_module._Around, *args: object) -> Answer | None:
        answer = real(self, *args)  # pyrefly: ignore[bad-argument-count]
        if answer is not None:
            answers[type(answer).__name__] += 1
        return answer

    monkeypatch.setattr(rewrites_module._Around, "ask", counted)

    ran = run_rewrites(COUNTED, {"s": "0", "n": 0}, FakeRewrites(['s == "1e-30"']))

    tally = ran.result.rewrite_solves
    assert tally is not None
    assert total(tally.counts) == sum(answers.values())
    asked = [record for record in ran.records if record.solver_seconds is not None]
    assert ran.result.solver.sat == len(asked)


# Given a reply that holds no expression
# When the run goes on without a rewrite solve
# Then the run has no rewrite tally
def test_a_rewrite_that_never_reaches_the_solver_adds_no_tally() -> None:
    ran = run_rewrites(TEXT, {"s": "0"}, FakeRewrites(["this is not code"]))

    assert ran.result.rewrite_solves is None


# Given `float(s) == 1e-30`, which cvc5 runs out of a 3 s limit on, and a reply that is the same
# expression
# When pyct runs it with `--llm summaries --solver-timeout 3`
# Then stderr holds the passes' tally, then the rewrite tries' own, the tries' timeouts apart
def test_the_stderr_summary_counts_a_try_s_timed_out_solves_apart(
    stub: Stub, tmp_path: Path
) -> None:
    stub.reply = "float(s) == 1e-30"

    result = llm_run(
        stub.port, tmp_path, '{"s": "0"}', "--llm", "summaries", "--solver-timeout", "3",
        target=TEXT,
    )  # fmt: skip

    assert result.returncode == 0, result.stderr
    lines = result.stderr.splitlines()
    at = lines.index("solver: 1 sat, 0 unsat, 0 unknown, 1 timeout")
    assert lines[at + 1].startswith("solver seconds: ")
    assert lines[at + 2] == "summary solves: 0 sat, 0 unsat, 0 unknown, 4 timeout"
    seconds = re.fullmatch(
        r"summary solve seconds: 0\.000 sat, 0\.000 unsat, 0\.000 unknown, (\d+\.\d{3}) timeout",
        lines[at + 3],
    )
    assert seconds is not None, lines[at + 3]
    assert float(seconds[1]) >= 11
