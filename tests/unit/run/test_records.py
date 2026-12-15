"""An input's record holds what its call did, the recorded runs of its loss sites among it, and a
pass's input takes the source of the fork it was aimed at."""

import pytest

from pyct.branches.plan import Plan, plan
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


def aimed(*versions: str) -> Plan:
    forks = (
        Branch(["<", "x", 3], True, Site("m.py", 2, 3)),
        Branch([">", "t", 3], False, Site("m.py", 5, 3), versions=frozenset(versions)),
    )
    wanted = plan(forks)
    assert wanted is not None
    return wanted


@pytest.mark.parametrize(
    ("versions", "given", "source"),
    [
        (("m.f",), Source.SOLVER, Source.REWRITE),
        ((), Source.SOLVER, Source.SOLVER),
        (("m.f",), Source.SUMMARY, Source.SUMMARY),
    ],
)
def test_a_pass_s_input_is_the_version_s_when_the_solver_aimed_at_a_marked_fork(
    versions: tuple[str, ...], given: Source, source: Source
) -> None:
    assert source_of(aimed(*versions), given, frozenset()) is source


@pytest.mark.parametrize(
    ("versions", "source"),
    [
        (("m.f",), Source.SOLVER),
        (("m.f", "m.g"), Source.SOLVER),
        (("m.f", "m.h"), Source.SOLVER),
    ],
)
def test_an_input_for_a_timed_out_version_s_fork_says_solver(
    versions: tuple[str, ...], source: Source
) -> None:
    # Given the fork aimed at, which the versions in `versions` made, with `m.f` and `m.g`
    # taken out of use on a timeout
    wanted = aimed(*versions)

    # When the solver's answer for it gave an input
    labeled = source_of(wanted, Source.SOLVER, frozenset({"m.f", "m.g"}))

    # Then it says solver, since a version of the fork timed out
    assert labeled is source


def test_an_input_for_a_fork_with_any_timed_out_version_says_solver() -> None:
    # Given the fork aimed at, which `m.f` and `m.g` made, with only `m.f` taken out of use on
    # a timeout
    wanted = aimed("m.f", "m.g")

    # When the solver's answer for it gave an input
    labeled = source_of(wanted, Source.SOLVER, frozenset({"m.f"}))

    # Then it says solver, though `m.g` is still in use
    assert labeled is Source.SOLVER


def test_an_input_for_a_fork_whose_versions_are_all_in_use_says_rewrite() -> None:
    # Given the fork aimed at, which `m.h` and `m.k` made, with only other versions, `m.f` and
    # `m.g`, taken out of use on a timeout
    wanted = aimed("m.h", "m.k")

    # When the solver's answer for it gave an input
    labeled = source_of(wanted, Source.SOLVER, frozenset({"m.f", "m.g"}))

    # Then it says rewrite
    assert labeled is Source.REWRITE


def test_a_tally_leaves_out_a_solve_the_solver_failed_on() -> None:
    tally = solver_tally([(Timeout(), 1.5), (Error("cvc5 crashed"), 0.25)])

    assert tally == SolverTally(SolverCounts(0, 0, 0, 1), SolverSeconds(0.0, 0.0, 0.0, 1.5))
