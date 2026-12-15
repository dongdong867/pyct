import json

from pyct.config.goal import Goal
from pyct.core.foundation.branch import (
    Branch,
    Changed,
    Expression,
    GoingIn,
    LossKind,
    LossRun,
    Site,
)
from pyct.results.coverage import Coverage
from pyct.results.failure import Failure, FailureKind
from pyct.results.jsonl import render, render_summary
from pyct.results.llm_asks import LlmUse
from pyct.results.printed import printed
from pyct.results.record import (
    Aim,
    DowngradeCount,
    Environment,
    InputRecord,
    Miss,
    MissWhy,
    RunResult,
    SolverCounts,
    SolverSeconds,
    SolverTally,
    Source,
    Stop,
    StopKind,
)
from tests.unit.environment import ENVIRONMENT

FORK = Branch(expression=["<", "x", 10], taken=True, site=Site(file="m.py", line=5, col=7))
COVERAGE = Coverage(covered={"m.py": frozenset({6, 5})}, lines={"m.py": frozenset(range(1, 8))})
SEED = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset({5}))
SOLVED = InputRecord(args={"x": 12}, forks=(), covered_lines=frozenset({6}), source=Source.SOLVER)
MISS = Miss(site=Site(file="m.py", line=5, col=7), why=MissWhy.UNSAT)


def test_render_is_one_json_line_with_sorted_lines() -> None:
    record = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset({6, 5}))

    line = render(record, COVERAGE)

    assert "\n" not in line
    assert json.loads(line) == {
        "args": {"x": 1},
        "forks": [],
        "covered": {"m.py": [5, 6]},
        "total": {"m.py": 7},
        "failure": None,
        "downgrades": [],
        "source": "seed",
        "aim": None,
        "mismatch_at": None,
        "solver_seconds": None,
    }


def test_render_leaves_the_recorded_runs_of_loss_sites_off_the_line() -> None:
    site = Site(file="m.py", line=5, col=4)
    run = LossRun(
        site,
        "__pow__",
        LossKind.OPERATION,
        (GoingIn("arg1", "1", tracked=True),),
        (Changed("answer", "2"),),
    )
    record = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset({5}), losses=(run,))

    assert render(record, COVERAGE) == render(SEED, COVERAGE)


def test_render_writes_each_fork_with_its_site_and_expression() -> None:
    record = InputRecord(args={"x": 1}, forks=(FORK,), covered_lines=frozenset({5}))

    payload = json.loads(render(record, COVERAGE))

    assert payload["forks"] == [
        {"file": "m.py", "line": 5, "col": 7, "taken": True, "expression": ["<", "x", 10]}
    ]


def test_render_puts_the_forks_between_the_args_and_the_coverage() -> None:
    record = InputRecord(args={"x": 1}, forks=(FORK,), covered_lines=frozenset({5}))

    payload = json.loads(render(record, COVERAGE))

    assert list(payload) == [
        "args",
        "forks",
        "covered",
        "total",
        "failure",
        "downgrades",
        "source",
        "aim",
        "mismatch_at",
        "solver_seconds",
    ]


def test_render_keeps_the_forks_in_execution_order() -> None:
    second = Branch(expression="y", taken=False, site=Site(file="m.py", line=9, col=3))
    record = InputRecord(args={"x": 1}, forks=(FORK, second), covered_lines=frozenset({5}))

    payload = json.loads(render(record, COVERAGE))

    assert [fork["line"] for fork in payload["forks"]] == [5, 9]


def test_render_writes_the_failure_as_its_kind_and_detail() -> None:
    failure = Failure(kind=FailureKind.TARGET_RAISED, detail="ValueError: too small")
    record = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset(), failure=failure)

    payload = json.loads(render(record, COVERAGE))

    assert payload["failure"] == {"kind": "target_raised", "detail": "ValueError: too small"}


def test_render_lists_the_downgrades_in_order_with_their_counts() -> None:
    record = InputRecord(
        args={"x": 1},
        forks=(),
        covered_lines=frozenset(),
        downgrades=(
            DowngradeCount(name="__abs__", count=3, site=Site(file="m.py", line=4, col=8)),
            DowngradeCount(name="__add__", count=1, site=Site(file="n.py", line=2, col=11)),
        ),
    )

    payload = json.loads(render(record, COVERAGE))

    # each entry says where its calls were made, a fork's site written the same way
    assert payload["downgrades"] == [
        {"name": "__abs__", "count": 3, "file": "m.py", "line": 4, "col": 8},
        {"name": "__add__", "count": 1, "file": "n.py", "line": 2, "col": 11},
    ]


def test_render_keeps_the_traceback_off_the_line() -> None:
    # the traceback is for the person reading stderr; the line stays one kind and one detail
    failure = Failure(
        kind=FailureKind.PYCT_BUG, detail="RuntimeError: boom", traceback="Traceback...\nboom\n"
    )
    record = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset(), failure=failure)

    payload = json.loads(render(record, COVERAGE))

    assert payload["failure"] == {"kind": "pyct_bug", "detail": "RuntimeError: boom"}


def test_render_writes_a_seed_as_coming_from_the_seed_with_nothing_aimed_at() -> None:
    record = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset())

    payload = json.loads(render(record, COVERAGE))

    assert payload["source"] == "seed"
    assert payload["aim"] is None
    assert payload["mismatch_at"] is None


def test_render_writes_the_aim_as_its_site_and_its_position() -> None:
    record = InputRecord(
        args={"x": 12},
        forks=(FORK,),
        covered_lines=frozenset({5}),
        source=Source.SOLVER,
        aim=Aim(site=Site(file="m.py", line=5, col=7), position=0),
    )

    payload = json.loads(render(record, COVERAGE))

    assert payload["source"] == "solver"
    assert payload["aim"] == {"file": "m.py", "line": 5, "col": 7, "position": 0}


def test_render_writes_the_position_where_the_input_left_the_plan() -> None:
    record = InputRecord(
        args={"x": 12},
        forks=(FORK,),
        covered_lines=frozenset({5}),
        source=Source.SOLVER,
        aim=Aim(site=Site(file="m.py", line=5, col=7), position=1),
        mismatch_at=1,
    )

    payload = json.loads(render(record, COVERAGE))

    assert payload["mismatch_at"] == 1


def summarized(
    *records: InputRecord,
    stopped: StopKind | Stop = StopKind.NO_FORK,
    misses: tuple[Miss, ...] = (),
) -> dict[str, object]:
    """The summary of a run whose only facts that matter here are its records and misses.

    A bare kind is the usual case; a whole ``Stop`` is for the kinds that
    carry more than their name.
    """
    result = RunResult(
        entry="m::f",
        records=records,
        coverage=Coverage(
            covered={"m.py": frozenset({6, 5})}, lines={"m.py": frozenset(range(1, 8))}
        ),
        stopped=stopped if isinstance(stopped, Stop) else Stop(kind=stopped),
        environment=ENVIRONMENT,
        misses=misses,
    )
    return json.loads(render_summary(result))


def test_render_summary_is_one_json_line_with_its_keys_in_order() -> None:
    line = render_summary(
        RunResult(
            entry="m::f",
            records=(SEED,),
            coverage=COVERAGE,
            stopped=Stop(kind=StopKind.NO_FORK),
            environment=ENVIRONMENT,
        )
    )

    assert "\n" not in line
    assert list(json.loads(line)) == [
        "stopped",
        "goal",
        "inputs",
        "solver",
        "solver_seconds",
        "misses",
        "covered",
        "total",
        "uncovered",
        "why_uncovered",
        "environment",
        "llm",
    ]


def test_render_summary_says_why_the_run_stopped_and_how_many_inputs_ran() -> None:
    payload = summarized(SEED, SOLVED, stopped=StopKind.BUDGET)

    assert payload["stopped"] == "budget spent"
    assert payload["inputs"] == 2


def test_render_summary_says_the_run_s_goal() -> None:
    covered = Coverage(covered={}, lines={})
    result = RunResult("m::f", (), covered, Stop(StopKind.BUDGET), ENVIRONMENT, goal=Goal.BUGS)

    assert summarized()["goal"] == "coverage"
    assert json.loads(render_summary(result))["goal"] == "bugs"


def test_render_summary_reads_the_plateau_into_why_the_run_stopped() -> None:
    payload = summarized(SEED, SOLVED, stopped=Stop(kind=StopKind.NO_GAIN, plateau=3))

    assert payload["stopped"] == "no gain in 3 inputs"


def test_render_summary_counts_the_solver_answers_by_kind() -> None:
    payload = summarized(SEED, SOLVED, misses=(MISS,))

    assert payload["solver"] == {"sat": 1, "unsat": 1, "unknown": 0, "timeout": 0}


def test_render_summary_writes_each_miss_as_its_site_and_the_answer() -> None:
    timed_out = Miss(site=Site(file="m.py", line=9, col=3), why=MissWhy.TIMEOUT, solver_seconds=2)

    payload = summarized(SEED, misses=(MISS, timed_out))

    assert payload["misses"] == [
        {"file": "m.py", "line": 5, "col": 7, "why": "unsat", "solver_seconds": 0.0},
        {"file": "m.py", "line": 9, "col": 3, "why": "timeout", "solver_seconds": 2.0},
    ]


def test_render_writes_the_seconds_of_an_ask_to_the_millisecond() -> None:
    record = InputRecord(args={"x": 1}, forks=(), covered_lines=frozenset(), solver_seconds=0.12345)

    assert json.loads(render(record, COVERAGE))["solver_seconds"] == 0.123


def test_render_summary_sums_the_seconds_of_the_asks_by_answer() -> None:
    solved = InputRecord(args={"x": 2}, forks=(), covered_lines=frozenset(), solver_seconds=0.0004)
    unsat = Miss(site=Site(file="m.py", line=5, col=7), why=MissWhy.UNSAT, solver_seconds=0.25)
    again = Miss(site=Site(file="m.py", line=6, col=7), why=MissWhy.UNSAT, solver_seconds=0.5)

    payload = summarized(SEED, solved, misses=(unsat, again))

    assert payload["solver_seconds"] == {"sat": 0.0, "unsat": 0.75, "unknown": 0.0, "timeout": 0.0}


def _with_tally(tally: SolverTally | None) -> RunResult:
    return RunResult(
        entry="m::f",
        records=(SEED,),
        coverage=COVERAGE,
        stopped=Stop(kind=StopKind.NO_FORK),
        environment=ENVIRONMENT,
        rewrite_solves=tally,
    )


# Given a run whose rewrite tries made 4 solves, all ending in a timeout
# When the summary line is rendered
# Then the two summary keys follow the solver keys, with the counts and the seconds to the
# millisecond
def test_render_summary_writes_the_summary_solves_beside_the_solver() -> None:
    tally = SolverTally(
        counts=SolverCounts(sat=0, unsat=0, unknown=0, timeout=4),
        seconds=SolverSeconds(sat=0.0, unsat=0.0, unknown=0.0, timeout=3.6254),
    )

    payload = json.loads(render_summary(_with_tally(tally)))

    assert list(payload)[3:7] == [
        "solver",
        "solver_seconds",
        "summary_solves",
        "summary_solve_seconds",
    ]
    assert payload["summary_solves"] == {"sat": 0, "unsat": 0, "unknown": 0, "timeout": 4}
    assert payload["summary_solve_seconds"] == {
        "sat": 0.0,
        "unsat": 0.0,
        "unknown": 0.0,
        "timeout": 3.625,
    }


def test_render_summary_without_summary_solves_writes_today_s_keys() -> None:
    payload = json.loads(render_summary(_with_tally(None)))

    assert "summary_solves" not in payload
    assert "summary_solve_seconds" not in payload


def test_render_summary_keeps_the_llm_entry_beside_summary_solves() -> None:
    tally = SolverTally(
        counts=SolverCounts(sat=1, unsat=0, unknown=0, timeout=0),
        seconds=SolverSeconds(sat=0.5, unsat=0.0, unknown=0.0, timeout=0.0),
    )
    use = LlmUse("openai:gpt-6-luna", ("summaries",), asks=2, tokens_in=10, tokens_out=5)

    with_tally = json.loads(render_summary(_with_tally(tally), use))["llm"]
    without = json.loads(render_summary(_with_tally(None), use))["llm"]

    assert with_tally == without


def test_render_summary_writes_the_coverage_the_way_an_input_line_does() -> None:
    payload = summarized(SEED)

    assert payload["covered"] == {"m.py": [5, 6]}
    assert payload["total"] == {"m.py": 7}


def test_render_summary_lists_the_lines_no_input_ran() -> None:
    payload = summarized(SEED)

    # the lines the file has, less the ones the run covered, ascending
    assert payload["uncovered"] == {"m.py": [1, 2, 3, 4, 7]}


def test_render_summary_leaves_a_fully_covered_file_an_empty_list() -> None:
    result = RunResult(
        entry="m::f",
        records=(SEED,),
        coverage=Coverage(covered={"m.py": frozenset({1, 2})}, lines={"m.py": frozenset({1, 2})}),
        stopped=Stop(kind=StopKind.NO_FORK),
        environment=ENVIRONMENT,
    )

    # uncovered is keyed like total, so a file it counts is on the line either way
    assert json.loads(render_summary(result))["uncovered"] == {"m.py": []}


def test_render_summary_names_the_python_the_cvc5_the_platform_and_the_isolation() -> None:
    payload = summarized(SEED)

    assert payload["environment"] == {
        "python": "3.12.0",
        "cvc5": "1.2.1",
        "platform": "Test-1.0-arm64",
        "isolated": True,
    }


def test_render_summary_names_no_cvc5_when_the_probe_failed() -> None:
    result = RunResult(
        entry="m::f",
        records=(SEED,),
        coverage=COVERAGE,
        stopped=Stop(kind=StopKind.NO_FORK),
        environment=Environment(
            python="3.12.0", cvc5=None, platform="Test-1.0-arm64", isolated=True
        ),
    )

    assert json.loads(render_summary(result))["environment"]["cvc5"] is None


def _rebuilt(passes: int) -> Expression:
    """`s = s[:1] + s[2:]` run ``passes`` times: written out, it doubles with each pass."""
    term: Expression = "s"
    for _ in range(passes):
        term = ["+", ["[:]", term, None, 1], ["[:]", term, 2, None]]
    return ["==", term, "'abc'"]


def test_render_writes_an_expression_past_the_cap_cut() -> None:
    fork = Branch(expression=_rebuilt(40), taken=False, site=Site(file="m.py", line=5, col=7))
    record = InputRecord(args={"s": "abc"}, forks=(fork,), covered_lines=frozenset({5}))

    payload = json.loads(render(record, COVERAGE))

    # the line holds what printed hands it: the top of the expression, with parts cut from it
    expression = payload["forks"][0]["expression"]
    assert expression == printed(fork.expression)
    assert '["...", ' in json.dumps(expression)
