"""An input's record holds what its call did, the recorded runs of its loss sites among it, and a
pass's input takes the source of the fork it was aimed at."""

import pytest

from pyct.branches.plan import plan
from pyct.core.foundation.branch import Branch, Changed, GoingIn, LossKind, LossRun, Site
from pyct.execution.execute import ExecutionResult
from pyct.results.record import InputRecord, SolverCounts, SolverSeconds, SolverTally, Source
from pyct.run.records import record_of, solver_tally, source_of
from pyct.solver.answer import Error, Timeout

RUN = LossRun(
    Site(file="m.py", line=3, col=4),
    "__pow__",
    LossKind.OPERATION,
    (GoingIn("arg1", "2", tracked=True),),
    (Changed("answer", "2"),),
)


def test_a_record_holds_the_recorded_runs_of_its_call_s_loss_sites() -> None:
    executed = ExecutionResult(lines=frozenset({3}), branches=(), losses=(RUN,))

    record = record_of({"n": 2}, executed)

    assert record.losses == (RUN,)
    assert InputRecord(args={}, forks=(), covered_lines=frozenset()).losses == ()


def aimed(*, summary: bool) -> object:
    forks = (
        Branch(["<", "x", 3], True, Site("m.py", 2, 3)),
        Branch([">", "t", 3], False, Site("m.py", 5, 3), summary=summary),
    )
    return plan(forks)


@pytest.mark.parametrize(
    ("summary", "given", "source"),
    [
        (True, Source.SOLVER, Source.REWRITE),
        (False, Source.SOLVER, Source.SOLVER),
        (True, Source.SUMMARY, Source.SUMMARY),
    ],
)
def test_a_pass_s_input_is_the_version_s_when_the_solver_aimed_at_a_marked_fork(
    summary: bool, given: Source, source: Source
) -> None:
    wanted = aimed(summary=summary)
    assert wanted is not None

    assert source_of(wanted, given) is source  # type: ignore[arg-type]


def test_a_tally_leaves_out_a_solve_the_solver_failed_on() -> None:
    tally = solver_tally([(Timeout(), 1.5), (Error("cvc5 crashed"), 0.25)])

    assert tally == SolverTally(SolverCounts(0, 0, 0, 1), SolverSeconds(0.0, 0.0, 0.0, 1.5))
