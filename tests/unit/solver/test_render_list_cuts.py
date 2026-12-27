"""A list cut again and again at clamps the input's own values settle: the settled program first,
the unsettled one after a settled unsat, and that one given up past the steps its reads share."""

from typing import Any

import pytest

from pyct.binding.bind import Seed, bind
from pyct.binding.model import apply
from pyct.core.foundation.branch import Branch, SinkItem
from pyct.solver import cvc5 as cvc5_module
from pyct.solver.answer import Sat, Unknown, Unsat
from pyct.solver.cvc5 import solve
from pyct.solver.declared import Program
from tests.unit.solver.agreement import needs_cvc5


def _cut(times: int) -> tuple[Seed, tuple[Branch, ...]]:
    """``items[1:2] = [n]`` ``times`` times on ``[5]``, then ``items[-1] == 99`` flipped: only a
    list of three items or more ends in 99, which the clamps settled as the input had them rule
    out, so only the unsettled program answers."""
    args: dict[str, object] = {"items": [5]}
    sink: list[SinkItem] = []
    items: Any = bind(args, sink)["items"]
    for value in range(times):
        items[1:2] = [value]
    bool(items[-1] == 99)
    *forks, last = [item for item in sink if isinstance(item, Branch)]
    return Seed.of(args), (*forks, Branch(last.expression, not last.taken, last.site))


@needs_cvc5
@pytest.mark.parametrize(
    ("times", "limit"),
    [
        # the limit sets the steps one read gets: a read through six cuts runs past those of
        # 5 s, so the settled program answers unsat, then the unsettled one answers, in 0.1 s
        # where the machine is loaded. At 10 s the unsettled one is asked alone
        (6, 5.0),
        # the reads through more cuts run past the steps of 10 s too, and fit the unsettled
        # program's: cvc5 took 1.5 s on eight cuts on a loaded machine. Nine fit as well, as
        # the test below shows, but took over 8 s
        (7, 10.0),
        (8, 10.0),
    ],
)
def test_a_list_cut_past_what_the_input_held_is_solved_unsettled(times: int, limit: float) -> None:
    seed, path = _cut(times)

    answer = solve(path, seed.leaves, limit, seed.lists, seed.values)

    assert isinstance(answer, Sat), answer
    solved: Any = apply(seed, answer.model).args
    assert len(solved["items"]) >= 3 and solved["items"][-1] == 99


@pytest.mark.parametrize(
    ("times", "limit", "asked"),
    [
        (8, 1.0, True),
        (9, 1.0, False),
        (8, 2.0, True),
        (9, 2.0, False),
        (9, 5.0, True),
        (10, 5.0, False),
        (9, 10.0, True),
        (10, 10.0, False),
    ],
)
def test_the_unsettled_program_is_asked_where_its_steps_fit_the_limit(
    monkeypatch: pytest.MonkeyPatch, times: int, limit: float, asked: bool
) -> None:
    # the steps a limit allows grow with its square root: eight cuts fit 1 s and 2 s, nine fit
    # 5 s and 10 s, and one cut more is given up. cvc5 is not run: the settled programs answer
    # unsat, and the unsettled one, written only where its steps fit, sat
    unsettled: list[Program] = []

    def answered(written: Program, timeout: float) -> Any:
        if written.narrowed:
            return Unsat(), frozenset()
        unsettled.append(written)
        return Sat({}), frozenset()

    monkeypatch.setattr(cvc5_module, "_ask", answered)
    seed, path = _cut(times)

    answer = solve(path, seed.leaves, limit, seed.lists, seed.values)

    assert (answer, len(unsettled)) == ((Sat({}), 1) if asked else (Unknown(), 0))


@needs_cvc5
@pytest.mark.parametrize(("times", "limit"), [(9, 2.0), (10, 10.0), (11, 10.0)])
def test_an_unsettled_program_past_its_shared_steps_never_reaches_cvc5(
    monkeypatch: pytest.MonkeyPatch, times: int, limit: float
) -> None:
    # nine cuts double the reads past what a 2 s limit gives them, and ten past the 10 s
    # default: an unknown, with cvc5 asked only about the settled program, and for its core
    seed, path = _cut(times)
    asks: list[str] = []
    ask = cvc5_module._ask

    def counted(written: Program, timeout: float) -> Any:
        asks.append(written.text)
        return ask(written, timeout)

    monkeypatch.setattr(cvc5_module, "_ask", counted)

    answer = solve(path, seed.leaves, limit, seed.lists, seed.values)

    assert answer == Unknown()
    # the settled program held the list's length small, so its unsat asks for the core
    settled, cored = asks
    assert ":named size!" not in settled
    assert cored.startswith("(set-option :dump-unsat-cores true)\n") and ":named size!" in cored
