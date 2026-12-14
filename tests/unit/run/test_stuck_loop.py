"""The loop holds a stuck moment on either rule, at most 3 that ask, and a tool's input there
joins the run as any input does."""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import pytest

from pyct.binding.bind import Seed
from pyct.branches.plan import plan
from pyct.branches.tree import Tree
from pyct.config.budget import Budget
from pyct.config.limits import Limits
from pyct.config.plateau import Plateau
from pyct.core.foundation.branch import Branch, Expression
from pyct.execution.execute import ExecutionResult
from pyct.results.causes import Reason, Tries, WhyEntry
from pyct.results.coverage import Scope
from pyct.results.record import InputRecord, Source, Stop, StopKind
from pyct.run.bounds import Bounds
from pyct.run.isolation import Inputs, Isolation
from pyct.run.loop import Loop, Looped, Start
from pyct.run.process import InputStartError
from pyct.run.stuck import Handled, Kind, Moment, Outcome, Stuck
from pyct.run.target import load_target
from pyct.run.tell import Tell, Told

# `parse(x)`: no fork at all, and its handler's lines never run
HANDLER = "targets.why.handler::parse"
# `counts(s)`: a loop counts the "z"s, and no fork reads the count; after the third input no
# input covers a new line
COUNTS = "targets.why.stuck::counts"
# `narrow(x)`: x < 5, then x < 10 under it
IMPLIED = "targets.flip.implied_check::narrow"

NO_LIMITS = Limits()


@dataclass
class Tool:
    """A tool that notes each moment it is handed, and may run one input at each."""

    kind: Kind
    asks: bool = True
    can_ask: bool = True
    runs: Mapping[str, object] | None = None
    pauses: float = 0.0
    moments: list[tuple[int, int, tuple[WhyEntry, ...]]] = field(default_factory=list)
    ran: list[object] = field(default_factory=list)
    told_of: list[tuple[int, InputRecord]] = field(default_factory=list)

    def heard(self, record: InputRecord, number: int) -> None:
        self.told_of.append((number, record))

    def waiting(self, moment: Moment) -> bool:
        return False

    def take(self, entries: tuple[WhyEntry, ...], moment: Moment) -> Handled:
        self.moments.append((moment.number, len(moment.run.records), entries))
        if self.pauses:
            moment.run.pause(self.pauses)
        if self.runs is not None:
            self.ran.append(moment.run.run_input(Seed.of(self.runs), Source.LLM_SEED))
        return Handled(tuple(Outcome.TOOK for _ in entries), asked=self.asks)


def loop_of(
    spec: str,
    tools: list[Tool],
    limits: Limits = NO_LIMITS,
    call: Callable[..., object] | None = None,
    seeds: int = 1,
) -> Loop:
    target = load_target(spec)
    told = Told(scope=Scope.of_module(target.file), tell=Tell(), imported=target.import_lines)
    inputs = call or Inputs(target, Isolation.IN_PROCESS)
    clock = inputs.clock if isinstance(inputs, Ticking) else time.monotonic
    return Loop(inputs, Bounds.of(limits, seeds), told, Stuck(tools, clock))  # pyrefly: ignore[bad-argument-type]


@dataclass
class Ticking:
    """The target's inputs, each moving a clock of the test's own on by its step, the n-th
    input by the n-th step and every later one by the last, so a run's stretch passes as its
    inputs run, whatever the machine's load."""

    spec: str
    steps: Sequence[float]
    ahead: float = 0.0
    calls: int = 0

    def __post_init__(self) -> None:
        self._inputs = Inputs(load_target(self.spec), Isolation.IN_PROCESS)

    def __call__(
        self, args: Mapping[str, object], until: float | None, terms: Mapping[str, Expression]
    ) -> ExecutionResult:
        self.ahead += self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        return self._inputs(args, until, terms)

    def clock(self) -> float:
        return time.monotonic() + self.ahead


# a budget whose quarter, 15000 s, passes in four inputs of 4000 s each
LONG = Limits(budget=Budget(60000.0), plateau=Plateau(inputs=10))


def go(loop: Loop, *seeds: Mapping[str, object]) -> Looped:
    return loop.go([Start(Seed.of(seed)) for seed in seeds])


def test_a_run_with_no_fork_left_and_a_line_missed_is_stuck() -> None:
    guesses = Tool(Kind.GUESSES)

    looped = go(loop_of(HANDLER, [guesses]), {"x": 1})

    # one moment: none comes again until an input runs after it
    [(number, inputs, entries)] = guesses.moments
    assert (number, inputs) == (1, 1)
    assert [(entry.lines, entry.reason) for entry in entries] == [((4, 5), Reason.HANDLER)]
    assert looped.stop == Stop(StopKind.NO_FORK)


def test_no_moment_comes_while_a_seed_waits() -> None:
    guesses = Tool(Kind.GUESSES)

    go(loop_of(HANDLER, [guesses]), {"x": 1}, {"x": 2})

    assert [inputs for _, inputs, _ in guesses.moments] == [2]


def test_a_tool_s_input_joins_the_run() -> None:
    guesses = Tool(Kind.GUESSES, runs={"x": 7})

    looped = go(loop_of(HANDLER, [guesses]), {"x": 1})

    assert [(record.args, record.source) for record in looped.records] == [
        ({"x": 1}, Source.SEED),
        ({"x": 7}, Source.LLM_SEED),
    ]
    assert guesses.ran == [looped.records[1]]
    # the moment's own input does not start another moment
    assert len(guesses.moments) == 1


def test_five_inputs_in_a_row_with_no_new_line_make_a_run_stuck() -> None:
    rewrites = Tool(Kind.REWRITES)
    limits = Limits(plateau=Plateau(inputs=10))

    go(loop_of(COUNTS, [rewrites], limits), {"s": ""})

    # inputs 4 to 8 gain nothing, then the count starts again after the moment, and the plateau
    # stops the run after the second
    assert [(number, inputs) for number, inputs, _ in rewrites.moments] == [(1, 8), (2, 13)]
    assert {entry.lines for _, _, entries in rewrites.moments for entry in entries} == {(14,)}


def test_a_run_holds_at_most_three_moments_that_ask() -> None:
    rewrites = Tool(Kind.REWRITES)

    go(loop_of(COUNTS, [rewrites], Limits(plateau=Plateau(inputs=40))), {"s": ""})

    assert [(number, inputs) for number, inputs, _ in rewrites.moments] == [
        (1, 8),
        (2, 13),
        (3, 18),
    ]


# space-out-stuck-moments-that-ask-nothing-the-wait-doubles
def test_moments_that_ask_nothing_come_after_5_10_20_then_40_inputs() -> None:
    rewrites = Tool(Kind.REWRITES, asks=False)

    go(loop_of(COUNTS, [rewrites], Limits(plateau=Plateau(inputs=100))), {"s": ""})

    # inputs 4 to 103 gain nothing, and the plateau stops the run after input 103
    assert [(number, inputs) for number, inputs, _ in rewrites.moments] == [
        (1, 8),
        (2, 18),
        (3, 38),
        (4, 78),
    ]


def test_a_wait_a_tool_pauses_for_moves_the_deadline() -> None:
    loop = loop_of(HANDLER, [Tool(Kind.GUESSES, pauses=60.0)], Limits())
    until = time.monotonic() + 3600
    loop.bounds = Bounds(until=until)

    go(loop, {"x": 1})

    assert loop.bounds.until == until + 60


def test_a_stop_a_tool_s_input_meets_ends_the_run() -> None:
    target = load_target(HANDLER)
    inputs = Inputs(target, Isolation.IN_PROCESS)
    calls: list[object] = []

    def second_refused(
        args: Mapping[str, object], until: float | None, terms: Mapping[str, Expression]
    ) -> ExecutionResult:
        calls.append(args)
        if len(calls) > 1:
            raise InputStartError("could not start a child process: refused")
        return inputs(args, until, terms)

    guesses = Tool(Kind.GUESSES, runs={"x": 7})

    looped = go(loop_of(HANDLER, [guesses], call=second_refused), {"x": 1})

    assert guesses.ran == [
        Stop(StopKind.COULD_NOT_START, "could not start a child process: refused")
    ]
    assert looped.stop == guesses.ran[0]
    assert len(looped.records) == 1


def test_a_run_with_no_tool_is_never_stuck() -> None:
    looped = go(loop_of(HANDLER, []), {"x": 1})

    assert looped.stop == Stop(StopKind.NO_FORK)
    assert len(looped.records) == 1


def test_the_inputs_in_a_row_count_from_after_the_last_seed() -> None:
    rewrites = Tool(Kind.REWRITES)
    # the seeds cover every line the solver reaches, so no input after them gains one, and the
    # last three seeds gain nothing either: the five in a row count only from after the sixth
    seeds = [{"s": ""}, {"s": "a"}, {"s": "z"}, {"s": ""}, {"s": ""}, {"s": ""}]
    loop = loop_of(COUNTS, [rewrites], Limits(plateau=Plateau(inputs=10)), seeds=len(seeds))

    go(loop, *seeds)

    assert [moment[:2] for moment in rewrites.moments] == [(1, 11), (2, 16)]


def test_the_causes_part_way_count_an_open_fork_as_not_tried() -> None:
    loop = loop_of(IMPLIED, [])
    loop.run_input(Seed.of({"x": 3}), Source.SEED)

    causes = loop.causes(None)

    taken = {entry.lines: entry.tries for entry in causes if entry.reason is Reason.NOT_TAKEN}
    assert taken == {(5,): Tries(not_tried=1), (6,): Tries(not_tried=1)}


def test_an_input_run_between_passes_that_left_its_plan_turns_no_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = loop_of(IMPLIED, [])
    go(loop, {"x": 0})
    first, second = loop.records[0].forks[:2]
    left = plan((Branch(first.expression, not first.taken, first.site), second))
    assert left is not None
    turned: list[object] = []
    monkeypatch.setattr(Tree, "turn", lambda self: turned.append(self))

    record = loop.run_input(Seed.of({"x": 0}), Source.SUMMARY, left)

    # the input took the seed's side, so it left the plan and covered no new line
    assert isinstance(record, InputRecord) and record.mismatch_at == 0
    assert turned == []


def test_each_tool_hears_each_kept_input_with_its_number() -> None:
    rewrites = Tool(Kind.REWRITES, runs={"s": "zz"})
    guesses = Tool(Kind.GUESSES)

    looped = go(
        loop_of(COUNTS, [rewrites, guesses], Limits(plateau=Plateau(inputs=10)), seeds=2),
        {"s": ""},
        {"s": "a"},
    )

    numbered = list(enumerate(looped.records, start=1))
    assert rewrites.told_of == numbered
    assert guesses.told_of == numbered
    # the seeds, the passes' inputs and the moments' inputs alike
    sources = {record.source for record in looped.records}
    assert sources == {Source.SEED, Source.SOLVER, Source.LLM_SEED}


def test_a_quarter_of_the_budget_with_no_new_line_makes_a_run_stuck_before_five_inputs() -> None:
    rewrites = Tool(Kind.REWRITES)

    go(loop_of(COUNTS, [rewrites], LONG, Ticking(COUNTS, [4000.0])), {"s": ""})

    # inputs 2 and 3 cover a new line; inputs 4 to 7 take 16000 s, and the 5-input rule would
    # wait for input 8; after the moment, inputs 8 to 11 do the same
    assert [moment[:2] for moment in rewrites.moments] == [(1, 7), (2, 11)]


def test_an_input_in_flight_as_the_stretch_ends_that_covers_a_new_line_starts_it_again() -> None:
    rewrites = Tool(Kind.REWRITES)
    # input 3, which covers line 12, takes 20000 s: the stretch ends while it runs
    ticking = Ticking(COUNTS, [4000.0, 4000.0, 20000.0, 1000.0])

    go(loop_of(COUNTS, [rewrites], LONG, ticking), {"s": ""})

    # no moment as the next pass starts: the 5 inputs in a row after input 3 come first
    assert [moment[:2] for moment in rewrites.moments][:1] == [(1, 8)]


def test_an_input_in_flight_as_the_stretch_ends_with_no_new_line_brings_the_moment() -> None:
    rewrites = Tool(Kind.REWRITES)
    # input 4, which covers no new line, takes 20000 s
    ticking = Ticking(COUNTS, [4000.0, 4000.0, 4000.0, 20000.0, 1000.0])

    go(loop_of(COUNTS, [rewrites], LONG, ticking), {"s": ""})

    # the moment comes before the next pick, once input 4 has run
    assert [moment[:2] for moment in rewrites.moments][:1] == [(1, 4)]


def test_the_stretch_counts_from_after_the_last_seed() -> None:
    rewrites = Tool(Kind.REWRITES)
    # the two seeds take 20000 s each, and the second covers no new line
    ticking = Ticking(COUNTS, [20000.0, 20000.0, 1000.0])
    loop = loop_of(COUNTS, [rewrites], LONG, ticking, seeds=2)

    go(loop, {"s": ""}, {"s": ""})

    # the first moment is the 5-input rule's, 5 inputs after the last of inputs 3 and 4, which
    # cover lines 11 and 12
    assert [moment[:2] for moment in rewrites.moments][:1] == [(1, 9)]
