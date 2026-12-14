"""Acceptance tests for the rewrite-a-condition-through-a-new-number story: a kept rewrite of the
number form stands in for its condition in later asks, so a later input is built from a tracked
number and solved on it.

Each runs ``run()`` with a fake ``RewriteProvider`` that answers fixed text, on
``targets.rewrites.digits::ends`` from ``{"s": "5"}``: line 8 holds ``int(s) > 10**30``, line 9
``s.endswith("7")`` and line 10 the return only a string ending in 7 reaches.
"""

from pyct.core.foundation.branch import Branch, Expression
from pyct.results.record import InputRecord, Source
from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    file_of,
    one_thread,  # noqa: F401
    run_rewrites,
)

ENDS = "targets.rewrites.digits::ends"
F = file_of("digits")
NUMBER = "n: int\nn > 10**30\ns = str(n)"
ENDSWITH_LINE = 9
RETURN_LINE = 10
# the seed, the rewrite's own input and its check's three more
CHECKED = 5


def names(expression: Expression) -> set[str]:
    """Each name an expression reads."""
    if isinstance(expression, str):
        return {expression}
    if isinstance(expression, list):
        return set().union(*(names(part) for part in expression[1:]), set())
    return set()


def later_input(records: list[InputRecord]) -> InputRecord:
    """The first input after the check's that runs the return. A check input is built from the
    number too, and one ending in 7 runs the return without a stand-in."""
    return next(record for record in records[CHECKED:] if RETURN_LINE in record.covered_lines)


# llm-rewrite-new-number
def test_a_kept_number_form_rewrite_stands_in_for_its_condition_in_a_later_ask() -> None:
    # Given a number-form reply for line 8, which the solver gave up on
    provider = FakeRewrites([NUMBER])

    # When the rewrite is kept and a later ask aims at line 9's true side
    ran = run_rewrites(ENDS, {"s": "5"}, provider)

    # Then a later input, solved with the rewrite in place of line 8, runs line 10, says
    # rewrite and holds no n
    later = later_input(ran.records)
    assert later.source is Source.REWRITE
    assert RETURN_LINE not in ran.result.coverage.uncovered[F]
    assert isinstance(later.args["s"], str)
    assert later.args["s"].isdigit() and later.args["s"].endswith("7")
    assert len(later.args["s"]) > 30
    assert set(later.args) == {"s"}
    assert len(provider.requests) == 1


# llm-rewrite-new-number
def test_a_later_input_is_solved_on_the_number() -> None:
    # Given the same run
    ran = run_rewrites(ENDS, {"s": "5"}, FakeRewrites([NUMBER]))

    # When the input that ran line 10 forked at line 9
    later = later_input(ran.records)
    [fork] = [
        fork for fork in later.forks if isinstance(fork, Branch) and fork.site.line == ENDSWITH_LINE
    ]

    # Then the fork reads the number n, and not s
    read = names(fork.expression)
    assert "n" in read
    assert "s" not in read
