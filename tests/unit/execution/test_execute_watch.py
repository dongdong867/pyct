"""execute tells a watch each fact of the call as it happens, before the call ends."""

from collections.abc import Mapping

from pyct.core.foundation.branch import Branch, Fact, FormulaDrop, LossRun, PieceRun, Site
from pyct.execution.execute import ExecutionContext, execute
from pyct.results.failure import Failure, FailureKind
from pyct.results.record import DowngradeCount


class Heard:
    """A watch that keeps what it was told, in order."""

    def __init__(self) -> None:
        self.told: list[tuple[object, ...]] = []
        self.reached: list[tuple[object, ...]] = []

    def fork(self, branch: Branch) -> None:
        self.told.append(("fork", branch.expression, branch.taken))

    def fact(self, fact: Fact) -> None:
        self.told.append(("fact", fact.expression, fact.taken))

    def line(self, number: int) -> None:
        self.told.append(("line", number))

    def downgrade(self, name: str, site: Site, count: int) -> None:
        self.told.append(("downgrade", name, site.line, count))

    def bound(self, note: str) -> None:
        self.told.append(("bound", note))

    # kept apart from the rest: what the call reached beyond its lines is test_execute_reach's
    def entered(self, lines: frozenset[int], branches: Mapping[int, frozenset[int]]) -> None:
        self.reached.append(("entered", lines, branches))

    def went(self, line: int, to: int) -> None:
        self.reached.append(("went", line, to))

    def piece(self, run: PieceRun) -> None:
        self.told.append(("piece", run))

    def loss(self, run: LossRun) -> None:
        self.told.append(("loss", run))

    def drop(self, drop: FormulaDrop) -> None:
        self.told.append(("drop", drop))

    def called_line(self, file: str, number: int) -> None:
        self.told.append(("called line", file, number))

    def called_entered(self, file: str, lines: frozenset[int]) -> None:
        self.told.append(("called entered", file, lines))


# compiled under a name of its own, so only its lines are traced, not the watch's
FORKS_THEN_RAISES = """\
def target(x):
    if x < 10:
        x >> x
    for _ in range(2):
        x >> x
    raise ValueError("late")
"""


def test_execute_tells_the_watch_each_fact_before_the_call_ends() -> None:
    namespace: dict[str, object] = {}
    exec(compile(FORKS_THEN_RAISES, "<watched>", "exec"), namespace)
    target = namespace["target"]
    assert callable(target)
    heard = Heard()
    ctx = ExecutionContext(fn=target, file="<watched>")

    result = execute(ctx, {"x": 3}, watch=heard)

    # every fact reached the watch as it happened, before the raise ended the call
    assert heard.told == [
        ("line", 2),
        ("fork", ["<", "x", 10], True),
        ("line", 3),
        ("downgrade", "__rshift__", 3, 1),
        ("line", 4),
        ("line", 5),
        ("downgrade", "__rshift__", 5, 1),
        ("downgrade", "__rshift__", 5, 2),
        ("line", 6),
    ]
    assert result.failure == Failure(kind=FailureKind.TARGET_RAISED, detail="ValueError: late")
    assert result.downgrades == (
        DowngradeCount(name="__rshift__", count=1, site=Site(file="<watched>", line=3, col=8)),
        DowngradeCount(name="__rshift__", count=2, site=Site(file="<watched>", line=5, col=8)),
    )
