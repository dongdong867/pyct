"""A rewrite that reads an object's fields, asked for another input it holds for: what the object's
constructor recorded is left out of the ask, so its ``unsat`` shows nothing once the constructor
recorded a fork, a fact or a downgrade. Each constructor here runs in a child and is asked about
with the real solver."""

import importlib
import time
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from pyct.binding.bind import Seed
from pyct.core.foundation.branch import Site
from pyct.execution.execute import ExecutionResult
from pyct.results.causes import Condition
from pyct.results.coverage import Scope
from pyct.rewrite.ask import GivenUp, Recorded, recorded
from pyct.rewrite.check import only_input
from pyct.rewrite.condition import Rewrite, rewrite_code
from pyct.run.model_runs import Building
from pyct.run.rewrites import _Around, _Child
from pyct.run.target import interception, load_target
from pyct.run.tell import Tell, Told
from tests.acceptance.llm_rewrites import one_thread  # noqa: F401

BUILDING = Building(checks={}, self_build=None)
CODE = """\
import math
import re


def f(order):
    return order


class Stores:
    def __init__(self, code):
        self.code = code


class Strips:
    def __init__(self, code):
        if code.startswith(" "):
            code = code.strip()
        self.code = code


class Catches:
    def __init__(self, settings):
        try:
            self.size = settings["size"]
        except KeyError:
            self.size = 5


class Ranks:
    def __init__(self, scores):
        self.score = scores["a"]
        self.rank = {"a": 0, "b": 4}[next(iter(scores))]


class Loses:
    def __init__(self, n):
        self.n = n
        self.size = math.isqrt(n * n)


class Matches:
    def __init__(self, code):
        self.code = code
        self.found = re.match("a", code)
"""


@dataclass(frozen=True)
class Shape:
    """A constructor's class, a rewrite that reads its object, the arguments of the input the
    rewrite runs on, those of the one its ask gives, and those of another it holds for."""

    cls: str
    expression: str
    origin: dict[str, object]
    first: dict[str, object]
    other: dict[str, object]


READS_CODE = 'order.code == "1e-30"'
SHAPES = {
    "a fork": Shape("Strips", READS_CODE, {"code": "0"}, {"code": "1e-30"}, {"code": " 1e-30"}),
    "a raise it caught": Shape(
        "Catches",
        "order.size == 5",
        {"settings": {"size": 0}},
        {"settings": {"size": 5}},
        {"settings": {}},
    ),
    "a fact beside a lookup": Shape(
        "Ranks",
        "order.score + order.rank == 5",
        {"scores": {"a": 0}},
        {"scores": {"a": 5}},
        {"scores": {"b": 0, "a": 1}},
    ),
    "a value lost at a call": Shape(
        "Loses", "order.n + order.size == 0", {"n": 1}, {"n": -1}, {"n": -2}
    ),
    "a call that answered None": Shape(
        "Matches",
        f"({READS_CODE}) | (order.found is not None)",
        {"code": "0"},
        {"code": "1e-30"},
        {"code": "a"},
    ),
}


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.ModuleType:
    """The constructors' module, loaded as a run loads its target."""
    (tmp_path / "built_orders.py").write_text(CODE)
    monkeypatch.syspath_prepend(str(tmp_path))
    with interception("built_orders::f"):
        load_target("built_orders::f")
        return importlib.import_module("built_orders")


def ran(shape: Shape) -> Recorded:
    """What the rewrite's run in a child, its object built from ``origin``, puts in an ask."""
    rewrite = rewrite_code(shape.expression, ("order",), "<rewrite m:2:7>", (), ("order",))
    assert isinstance(rewrite, Rewrite), rewrite
    args = {"order": {"__class__": f"built_orders::{shape.cls}", **shape.origin}}
    done = _Child(time.monotonic() + 30, BUILDING).run(rewrite.code, args)
    assert isinstance(done, ExecutionResult), done
    items = recorded(done, rewrite)
    assert isinstance(items, Recorded), items
    return items


def shown_alone(shape: Shape, file: str) -> bool:
    """Whether the real solver shows that the rewrite holds for ``first`` only."""

    def seed(args: dict[str, object]) -> Seed:
        return Seed.of({"order": {"__class__": f"built_orders::{shape.cls}", **args}})

    run = types.SimpleNamespace(
        bounds=types.SimpleNamespace(until=None, solver_timeout=10.0), tell_ask=lambda asked: None
    )
    told = Told(Scope.of_module(file), Tell())
    around = _Around(run, told, BUILDING, [])  # pyrefly: ignore[bad-argument-type]
    given = GivenUp(Condition(Site(file, 6, 4), True), None, seed(shape.origin), None)
    return only_input(ran(shape), seed(shape.first), given, around)


@pytest.mark.parametrize("left_out", SHAPES)
def test_a_constructor_that_recorded_something_shows_no_only_input(
    built: types.ModuleType, left_out: str
) -> None:
    shape = SHAPES[left_out]
    assert built.__file__ is not None

    # Given a rewrite that holds for two inputs, as plain Python says
    for args in (shape.first, shape.other):
        order = getattr(built, shape.cls)(**args)
        assert eval(shape.expression, {"order": order}) is True  # noqa: S307

    # Then neither is shown to be the only one
    assert shown_alone(shape, built.__file__) is False


def test_a_constructor_that_only_stores_its_argument_shows_the_only_input(
    built: types.ModuleType,
) -> None:
    assert built.__file__ is not None
    stores = Shape("Stores", READS_CODE, {"code": "0"}, {"code": "1e-30"}, {})

    assert shown_alone(stores, built.__file__) is True
