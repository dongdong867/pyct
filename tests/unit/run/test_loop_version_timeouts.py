"""A pass names the fork it aimed at as timed out only when the solver's own ask on a fork a
version made timed out."""

from pyct.binding.bind import Seed
from pyct.branches.plan import Plan
from pyct.branches.tree import Tree
from pyct.core.foundation.branch import Branch, Site
from pyct.results.coverage import Progress, Scope
from pyct.results.record import MissWhy
from pyct.run.bounds import Bounds
from pyct.run.loop import Asker, Attempt, Solved, Ways, _attempt
from pyct.run.tell import Ask
from pyct.solver.answer import Answer, Timeout, Unknown

LIMIT = 10.0
VERSIONS = frozenset({"builtins.bin"})


class _Answers(Asker):
    """An asker that answers each pass with ``answer``, after ``seconds``, given in the solver's
    place when ``in_place`` says so."""

    def __init__(self, answer: Answer, seconds: float = 0.0, in_place: bool = False) -> None:
        self.answer = answer
        self.seconds = seconds
        self.in_place = in_place

    def solved(self, wanted: Plan, origin: Seed, limit: float) -> Solved:
        ask = Ask(0, wanted.aim, wanted.path, ())
        return Solved(self.answer, self.seconds, ask, in_place=self.in_place)


def no_call(*args: object) -> object:
    raise AssertionError("no pass here runs an input")


def aimed_at(asker: Asker, versions: frozenset[str] = VERSIONS) -> Attempt:
    """The pass aimed at the flip of one fork, which the versions ``versions`` made."""
    tree = Tree()
    tree.add((Branch(["<", "x", 10], True, Site("m.py", 2, 7), versions=versions),))
    progress = Progress(Scope(file="", lines=frozenset()), frozenset())
    bounds = Bounds(solver_timeout=LIMIT)
    return _attempt(Ways(no_call, asker), {0: Seed.of({"x": 3})}, tree, bounds, progress)


def test_a_slow_unknown_on_a_version_s_fork_takes_nothing_out_of_use() -> None:
    attempt = aimed_at(_Answers(Unknown(), seconds=LIMIT))

    assert attempt.miss is not None and attempt.miss.why is MissWhy.UNKNOWN
    assert attempt.timed_out is None


def test_a_timeout_given_in_the_solver_s_place_takes_nothing_out_of_use() -> None:
    attempt = aimed_at(_Answers(Timeout(), in_place=True))

    assert attempt.miss is not None and attempt.miss.why is MissWhy.TIMEOUT
    assert attempt.timed_out is None


def test_a_timeout_on_a_fork_no_version_made_takes_nothing_out_of_use() -> None:
    attempt = aimed_at(_Answers(Timeout(), seconds=LIMIT), versions=frozenset())

    assert attempt.miss is not None and attempt.miss.why is MissWhy.TIMEOUT
    assert attempt.timed_out is None
