"""A called function's turn when the run's inputs run in pyct's own process: no ask, said once for
each function; and why a checked version could not come into use, by the answers its runs
recorded. Given records made by hand."""

import dataclasses
import json

import pytest

from pyct.core.foundation.branch import (
    Changed,
    DropReason,
    GoingIn,
    LossKind,
    LossRun,
    Site,
    VersionDrop,
)
from pyct.results.coverage import Scope
from pyct.run.call_turns import _dropped_call, kinds_unused_because
from pyct.run.notes import VersionNotUsed
from pyct.run.summaries import Summaries, VersionPlaces
from pyct.run.target import load_target
from pyct.run.tell import Tell, Told
from pyct.run.version_checks import AskedRun, CompleteRun
from tests.unit.run.test_summaries import POW_NAME, binned
from tests.unit.run.test_summaries_calls import (
    FILE,
    Fake,
    heard,
    one_thread,  # noqa: F401
    record,
    shift,
)

IN_PYCT_S_PROCESS = "inputs run in pyct's own process"


def test_inputs_in_pyct_s_own_process_skip_each_function_with_no_ask_said_once() -> None:
    fake, notes = Fake(), []
    told = Told(scope=Scope.of_module(FILE), tell=Tell(noted=notes.append))
    target = load_target("targets.summaries.calls::deep")
    summaries = Summaries(fake, target, told, places=VersionPlaces(lambda: False))

    summaries.between(heard(summaries, [record(shift(37, 8, 13, 2))]))
    summaries.between(heard(summaries, [record(shift(38, 8, 13, 3), binned(22, 8, 3))]))

    assert fake.requests == []
    assert notes == [
        VersionNotUsed(POW_NAME, IN_PYCT_S_PROCESS),
        VersionNotUsed("builtins.bin", IN_PYCT_S_PROCESS),
    ]


def answered(*texts: str) -> tuple[CompleteRun, ...]:
    """A recorded run of the function for each answer written as JSON text."""
    return tuple(CompleteRun(1, AskedRun((), (Changed("answer", each),))) for each in texts)


@pytest.mark.parametrize(
    "value",
    ["0", "1.5", '"z"', "true", "NaN", json.dumps([1, "a", True]), json.dumps((0.25, 3.0)), "[]"],
)
def test_a_version_whose_function_answers_an_int_float_str_or_bool_could_be_used(
    value: str,
) -> None:
    assert kinds_unused_because(answered("0", value)) is None


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (json.dumps([[1]]), "answer is a list that holds a list"),
        ('{"a": 1}', "answer is a dict"),
        ("null", "answer is None"),
        ("{", "answer is unreadable"),
    ],
)
def test_a_version_whose_function_answers_a_value_of_another_kind_is_not_used(
    value: str, reason: str
) -> None:
    assert kinds_unused_because(answered("0", value)) == reason


def test_a_dropped_call_is_counted_among_the_runs_that_hold_values() -> None:
    site = Site(file="t.py", line=3, col=7)
    unfit = LossRun(site, "bin", LossKind.CALL, (), (), unfit="None")
    held = LossRun(site, "bin", LossKind.CALL, (GoingIn("arg1", "12", tracked=True),), ())
    drop = VersionDrop(site, "builtins.bin", "1", "2", DropReason.MISMATCH, run=0)

    written = _dropped_call(drop, dataclasses.replace(record(), losses=(unfit, held)), "bin")

    assert written == "bin(12)"


@pytest.mark.parametrize(("run", "values"), [(1, "('aab', n=2)"), (None, "(...)")])
def test_a_dropped_call_by_name_is_written_with_its_values(run: int | None, values: str) -> None:
    site = Site(file="t.py", line=3, col=7)
    name = "re.match('a+b', _, n=_)"
    other = LossRun(site, "re.match", LossKind.CALL, (), (), unfit="None", call="re.match('x', _)")
    plain = LossRun(site, "re.match", LossKind.CALL, (GoingIn("arg1", "1", True),), ())
    first = LossRun(site, "re.match", LossKind.CALL, (), (), unfit="None", call=name)
    going = (GoingIn("arg1", '"aab"', True), GoingIn("arg2", "2", True, keyword="n"))
    failing = LossRun(site, "re.match", LossKind.CALL, going, (), unfit="a Match", call=name)
    drop = VersionDrop(site, name, "an object", "None", DropReason.MISMATCH, run=run)
    held = dataclasses.replace(record(), losses=(other, plain, first, failing))

    assert _dropped_call(drop, held, "match") == f"{name} with {values}"
