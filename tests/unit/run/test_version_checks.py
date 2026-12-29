"""A version's two checks in forked children: on the recorded calls in plain Python, each argument
by position or by keyword, and by the answer's JSON text, then on the latest call with its
tracked values as leaves."""

import json
import time
import types

import pytest

from pyct.core.foundation.branch import Changed, GoingIn
from pyct.run import model_runs
from pyct.run.version_checks import (
    AskedRun,
    CompleteRun,
    Ended,
    check_version,
    written_call,
)
from pyct.run.version_form import compiled_version


@pytest.fixture(autouse=True)
def one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_runs, "running", lambda: 1)


def call(number: int, answer: object, *going_in: tuple[object, bool]) -> CompleteRun:
    values = tuple(
        GoingIn(f"arg{at}", json.dumps(value), tracked)
        for at, (value, tracked) in enumerate(going_in, 1)
    )
    return CompleteRun(number, AskedRun(values, (Changed("answer", json.dumps(answer)),)))


def checked(
    code: str, runs: tuple[CompleteRun, ...], name: str, until: float | None = None
) -> str | Ended | None:
    found = compiled_version(code, f"<version {name}>")
    assert isinstance(found, types.CodeType), found
    return check_version(found, runs, name, until)


def test_a_version_is_called_by_position_with_the_receiver_first() -> None:
    # Given calls of str.index, each recorded with its receiver first
    runs = (call(1, 2, ("banana", True), ("n", False)), call(2, 0, ("abc", True), ("a", False)))

    # When a version whose first parameter is the receiver is checked on them
    reason = checked("def index(self, sub):\n    return self.find(sub)", runs, "index")

    # Then each call reaches it in that order, and it passes
    assert reason is None


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("return n", None),
        ("return n == 1", "abs(1) was 1, the version gave True"),
        ("return n * 1.0", "abs(1) was 1, the version gave 1.0"),
    ],
)
def test_a_version_s_answer_is_compared_by_its_json_text(body: str, reason: str | None) -> None:
    # Given a recorded call whose answer is the int 1
    runs = (call(1, 1, (1, True)),)

    # When a version answers with a value Python finds equal to it
    found = checked(f"def abs(n):\n    {body}", runs, "abs")

    # Then it passes only when its JSON text is the recorded one, and the refusal says the call
    assert found == reason


@pytest.mark.parametrize(
    ("body", "going_in", "answer"),
    [
        ("int(x)", 3.25, 3),
        ("float(x)", 3, 3.0),
        ("bool(x)", 3, True),
        ("sum(range(x))", 4, 6),
    ],
    ids=["int", "float", "bool", "range"],
)
def test_a_version_that_calls_a_conversion_passes_its_check(
    body: str, going_in: float, answer: object
) -> None:
    # Given a recorded call whose value going in was tracked
    runs = (call(1, answer, (going_in, True)),)

    # When a version calls a conversion on it and gives the recorded answer
    reason = checked(f"def f(x):\n    return {body}", runs, "f")

    # Then the conversion answers as plain Python's does, and the version passes
    assert reason is None


def test_a_version_that_calls_int_and_disagrees_is_refused_with_its_answer() -> None:
    # Given a recorded call f(3.25) whose answer is 3
    runs = (call(1, 3, (3.25, True)),)

    # When a version that calls int gives 4
    reason = checked("def f(x):\n    return int(x) + 1", runs, "f")

    # Then it is refused with the call, the real answer and the version's
    assert reason == "f(3.25) was 3, the version gave 4"


def test_a_version_whose_answer_on_the_latest_run_is_not_tracked_is_refused() -> None:
    # Given a recorded call whose value going in was tracked
    runs = (call(1, "0b101", (5, True)),)

    # When a version gives the recorded answer as a constant
    reason = checked("def bin(number):\n    return '0b101'", runs, "bin")

    # Then it passes on the recorded call, and is refused since its answer is not tracked
    assert reason == "its answer on bin(5) is not tracked"


def test_a_constant_answer_on_a_path_forked_on_a_tracked_value_passes() -> None:
    # Given a recorded call of bin on 0, whose value going in was tracked
    runs = (call(1, "0b0", (0, True)),)

    # When a version tests the tracked value and gives the recorded answer as a constant there
    reason = checked(
        "def bin(number):\n    if number == 0:\n        return '0b0'\n    return '0b1'", runs, "bin"
    )

    # Then it passes, since its answer on that path follows from the tracked value's fork
    assert reason is None


def test_a_version_that_loops_forever_is_refused_past_its_time_limit() -> None:
    # Given a recorded call of bin
    runs = (call(1, "0b101", (5, True)),)

    # When a version loops forever on it
    reason = checked("def bin(number):\n    while True:\n        pass", runs, "bin")

    # Then the time check ends the call, and the version is refused for it
    assert reason == "ran past its time limit on bin(5)"


def test_a_check_the_run_s_deadline_ends_is_ended_and_not_refused() -> None:
    # Given a run whose deadline comes before the check's own limit
    until = time.monotonic() + 0.2

    # When the version is still in one long call at that deadline
    ended = checked(
        "def f(n):\n    return math.factorial(10 ** 7)", (call(1, 1, (1, True)),), "f", until
    )

    # Then the check ended, and the version is not refused
    assert ended == Ended("the run's budget ran out")


# a version of `math.modf` whose two items are each tracked
MODF = "def modf(x):\n    whole = math.trunc(x) * 1.0\n    return (x - whole, whole)"


def test_a_tuple_answer_is_compared_to_the_recorded_array_by_its_json_text() -> None:
    # Given a recorded call of `math.modf` whose answer, a tuple, was recorded as a JSON array
    runs = (call(1, [0.25, 3.0], (3.25, True)),)

    # When a version that answers a tuple of the same items is checked on it
    reason = checked(MODF, runs, "modf")

    # Then it passes
    assert reason is None


def test_a_tuple_answer_with_a_tracked_item_passes_the_tracked_check() -> None:
    # Given a recorded call of `math.modf` whose value going in was tracked
    runs = (call(1, [0.25, 3.0], (3.25, True)),)

    # When a version answers a tuple whose first item is tracked and whose second is a constant
    reason = checked("def modf(x):\n    return (x - 3.0, 3.0)", runs, "modf")

    # Then it passes, since an item of its answer is tracked
    assert reason is None


def test_a_list_answer_of_constants_is_refused_as_not_tracked() -> None:
    # Given a recorded call of `math.modf` whose value going in was tracked
    runs = (call(1, [0.25, 3.0], (3.25, True)),)

    # When a version gives the recorded answer as a list of constants
    reason = checked("def modf(x):\n    return [0.25, 3.0]", runs, "modf")

    # Then it is refused, since no item of its answer is tracked
    assert reason == "its answer on modf(3.25) is not tracked"


def split_run(maxsplit: int) -> CompleteRun:
    """A recorded ``split(",", "a,b,c", maxsplit=...)``, its string and ``maxsplit`` tracked."""
    going_in = (
        GoingIn("arg1", '","', tracked=False),
        GoingIn("arg2", '"a,b,c"', tracked=True),
        GoingIn("arg3", json.dumps(maxsplit), tracked=True, keyword="maxsplit"),
    )
    answer = json.dumps("a,b,c".split(",", maxsplit))
    return CompleteRun(1, AskedRun(going_in, (Changed("answer", answer),)))


def test_a_recorded_call_writes_each_keyword_argument_by_its_name() -> None:
    assert written_call("split", split_run(1).run.going_in) == "split(',', 'a,b,c', maxsplit=1)"


def test_a_keyword_argument_reaches_its_name_past_another_parameter_in_both_checks() -> None:
    # Given a version with a parameter between, whose answer is tracked only where ``maxsplit``
    # arrives as 1: by position it would land on ``flags`` in either check
    code = (
        "def split(pattern, string, flags=0, maxsplit=0):\n"
        "    if maxsplit == 1:\n"
        "        return string.split(pattern, 1)\n"
        '    return ["a", "b", "c"]'
    )

    assert checked(code, (split_run(1),), "split") is None


def test_a_version_that_ignores_a_keyword_argument_is_refused_with_the_call() -> None:
    code = "def split(pattern, string, maxsplit=0):\n    return string.split(pattern)"

    reason = checked(code, (split_run(1),), "split")

    assert reason == (
        "split(',', 'a,b,c', maxsplit=1) was ['a', 'b,c'], the version gave ['a', 'b', 'c']"
    )


def test_a_note_in_a_version_s_own_code_gives_no_reason_to_refuse_it() -> None:
    # the plain list's append takes the tracked value and answers None, which the code reads
    runs = (call(1, "0b101", (5, True)),)

    reason = checked(
        "def bin(number):\n    seen = [].append(number)\n    return '0b101'", runs, "bin"
    )

    assert reason == "its answer on bin(5) is not tracked"
