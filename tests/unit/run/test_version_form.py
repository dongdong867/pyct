"""A version's form check: one function of any name, with loops, ifs and raises, its expressions
kept to a rewrite's rules."""

import types

import pytest

from pyct.core.foundation.branch import Changed, GoingIn
from pyct.intercept.model_code import Refused
from pyct.intercept.substitute import BOUND
from pyct.run import model_runs
from pyct.run.version_checks import AskedRun, CompleteRun, check_version
from pyct.run.version_form import CALL, FOLLOW, PAST, RUNS, TICK, TRACKED, compiled_version


@pytest.fixture(autouse=True)
def one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)


def refusal(code: str) -> str:
    found = compiled_version(code, "<version m.f>")
    assert isinstance(found, Refused)
    return found.reason


def test_a_version_may_loop_branch_and_raise() -> None:
    # Given a version with defaults, loops, ifs, break, continue, raise and early returns
    code = (
        "def index(self, sub, start=0, end=None):\n"
        '    """Find sub in self."""\n'
        "    if end is None:\n"
        "        end = len(self)\n"
        "    for at, c in enumerate(self):\n"
        "        if at < start:\n"
        "            continue\n"
        "        if self[at:at + len(sub)] == sub:\n"
        "            return at\n"
        "    at = start\n"
        "    while at < end:\n"
        "        if at > 100:\n"
        "            break\n"
        "        at += 1\n"
        "    else:\n"
        "        pass\n"
        "    raise ValueError('substring not found')\n"
    )

    # When the form check reads it
    found = compiled_version(code, "<version builtins.str.index>")

    # Then it compiles
    assert isinstance(found, types.CodeType), found


@pytest.mark.parametrize(
    "code",
    [
        "import os\ndef f(n):\n    return n",
        "from os import sep\ndef f(n):\n    return n",
        "def f(n):\n    import os\n    return n",
    ],
)
def test_a_version_that_imports_is_refused(code: str) -> None:
    assert refusal(code) == "a version may not import"


def test_a_version_that_calls_open_is_refused() -> None:
    assert refusal("def f(path):\n    return len(open(path).read())") == (
        "a version may not call open"
    )


def test_a_version_that_reads_an_attribute_is_refused() -> None:
    assert refusal("def f(n):\n    return n.real") == "a version may not read the attribute real"


def test_a_version_with_a_try_statement_is_refused() -> None:
    code = "def f(n):\n    try:\n        return 1 // n\n    except ValueError:\n        return 0"

    assert refusal(code) == "a version may not use a try statement"


def test_a_version_may_call_itself() -> None:
    # Given a version that calls itself by its own name, and a recorded call of it
    found = compiled_version(
        "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
        "<version math.factorial>",
    )
    assert isinstance(found, types.CodeType), found
    run = AskedRun((GoingIn("arg1", "5", True),), (Changed("answer", "120"),))

    # When it is checked on that call
    reason = check_version(found, (CompleteRun(1, run),), "factorial", None)

    # Then its name resolves to itself, and it passes
    assert reason is None


def test_pyct_s_driver_names_are_not_names_the_substitution_binds() -> None:
    # Given the six names the form writes into a version's module
    written = {TICK, CALL, PAST, FOLLOW, RUNS, TRACKED}

    # When they are set beside the names the substitution binds
    shared = written & set(BOUND)

    # Then none is a bound name, which would send the driver's own call back into pyct's
    assert shared == set()


def test_a_version_may_change_a_parameter_in_place() -> None:
    # Given a version written as the real `heapq.heappop` is: it assigns to an item of its
    # parameter, deletes an item, and calls a method as a statement
    code = (
        "def heappop(heap):\n"
        "    last = heap[-1]\n"
        "    del heap[-1]\n"
        "    if not heap:\n"
        "        return last\n"
        "    top = heap[0]\n"
        "    heap[0], heap[-1] = last, top\n"
        "    heap[0] += 1\n"
        "    heap.append(top)\n"
        "    return top\n"
    )

    # When the form check reads it
    found = compiled_version(code, "<version _heapq.heappop>")

    # Then it compiles
    assert isinstance(found, types.CodeType), found
