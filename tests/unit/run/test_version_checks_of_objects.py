"""The checks of a version of a call that answers None or an object: it gives None where the call
did and True where it gave an object, on every recorded call, and forks on a tracked value in one
of them."""

import json
import types

import pytest

from pyct.core.foundation.branch import Changed, GoingIn
from pyct.intercept.model_code import Refused
from pyct.run.version_checks import AskedRun, CompleteRun, check_version
from pyct.run.version_form import compiled_version
from tests.unit.run.test_summaries import one_thread  # noqa: F401

CALL = "re.match('a+b', _)"


def run(value: str, answer: str) -> CompleteRun:
    going_in = (GoingIn("arg1", json.dumps(value), tracked=True),)
    return CompleteRun(1, AskedRun(going_in, (Changed("answer", answer),), CALL))


RUNS = (run("aab", "true"), run("q", "null"))


def checked(body: str, runs: tuple[CompleteRun, ...] = RUNS) -> object:
    text = "def v(s):\n" + "".join(f"    {line}\n" for line in body.splitlines())
    code = compiled_version(text, "<version>")
    assert isinstance(code, types.CodeType), code.reason if isinstance(code, Refused) else code
    return check_version(code, runs, CALL, None)


def test_a_version_that_says_none_or_true_on_every_call_is_kept() -> None:
    assert checked('if s.startswith("a"):\n    return True\nreturn None') is None


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        pytest.param(
            "if s:\n    return True\nreturn None",
            f"{CALL} with ('q') was None, the version gave True",
            id="wrong on None",
        ),
        pytest.param(
            'return s.startswith("a")',
            f"{CALL} with ('q') was None, the version gave False, which is neither None nor True",
            id="a bool for None",
        ),
        pytest.param(
            'if s.startswith("a"):\n    return 1\nreturn None',
            f"{CALL} with ('aab') was an object, the version gave 1,"
            " which is neither None nor True",
            id="not True",
        ),
        pytest.param(
            "raise ValueError",
            f"{CALL} with ('aab') was an object, the version raised ValueError",
            id="raised",
        ),
    ],
)
def test_a_version_that_answers_otherwise_is_refused(body: str, reason: str) -> None:
    assert checked(body) == reason


def test_a_version_that_never_forks_is_refused() -> None:
    assert checked("return True", (run("aab", "true"),)) == (
        "it reads nothing pyct tracks: it forks on no tracked value in the recorded calls"
    )


def test_a_version_that_forks_on_an_earlier_call_alone_is_kept() -> None:
    # it reads nothing of a value once it is empty, as on the latest call here
    body = 'if len("x") > 1 or len(s) == 0:\n    return None\nif s[0] == "a":\n    return True'
    runs = (run("aab", "true"), run("", "null"))

    assert checked(body, runs) is None


def test_a_version_takes_the_values_of_both_blanks_in_order() -> None:
    going_in = (GoingIn("arg1", '"ab"', tracked=True), GoingIn("arg2", '"abc"', tracked=True))
    runs = (CompleteRun(1, AskedRun(going_in, (Changed("answer", "true"),), "f(_, _)")),)
    text = "def v(prefix, s):\n    if s.startswith(prefix):\n        return True\n    return None\n"
    code = compiled_version(text, "<version>")
    assert isinstance(code, types.CodeType)

    assert check_version(code, runs, "f(_, _)", None) is None
