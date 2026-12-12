"""A fresh interpreter gets the versions in use with its request, as text, compiles each one itself
through the compile and form check pyct's process uses, and fills core's table before its input
runs; its inputs then give the records forked inputs give."""

import os
import pickle
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from pyct.core.entry import losses
from pyct.core.entry.in_use import VERSIONS_IN_USE, VersionInUse
from pyct.execution.execute import ExecutionResult
from pyct.intercept.hook import Interception, intercepting
from pyct.intercept.model_code import Refused
from pyct.run.call_turns import VersionsInUse
from pyct.run.fresh import _request
from pyct.run.isolation import Inputs, Isolation
from pyct.run.target import load_target
from pyct.run.version_checks import VERSION_SECONDS
from pyct.run.version_form import compiled_version
from pyct.run.version_runner import (
    VersionInPyctProcessError,
    VersionRunner,
    VersionText,
    handed_versions,
    install,
)

NAME = "builtins.int.__pow__"
POW = "def __pow__(self, other, mod=None):\n    return self % mod\n"
# a text the form check refuses: it imports
REFUSED = "import os\n"
FILE = f"<version {NAME}>"
SHIFTS = """\
def f(n):
    k = pow(n, 1, 4)
    if k == 2:
        return 1
    return 0
"""
# the line and column of the loss site in `SHIFTS`, and the line of the condition after it
SITE, AFTER = (2, 8), 3
# the condition after the site, as a fork's expression writes it with `POW` in use
CONDITION = ["==", ["%", "n", 4], 2]


@pytest.fixture(autouse=True)
def versions() -> Iterator[dict[str, VersionInUse]]:
    """Core's table of versions in use, empty for the test and after it."""
    VERSIONS_IN_USE.clear()
    yield VERSIONS_IN_USE
    VERSIONS_IN_USE.clear()


def version_text(text: str = POW, name: str = NAME) -> VersionText:
    return VersionText(text, name, FILE, VERSION_SECONDS)


def compiled(text: VersionText) -> types.CodeType:
    code = compiled_version(text.text, text.file)
    assert not isinstance(code, Refused)
    return code


def test_the_versions_in_use_are_read_as_text_from_core_s_table(
    versions: dict[str, VersionInUse],
) -> None:
    text = version_text()
    VersionsInUse().use(text, compiled(text), "int.__pow__")

    assert handed_versions() == (text,)
    # a table filled by hand with a call of another kind hands nothing on for it
    versions["builtins.bin"] = VersionInUse(lambda *values: "0b0")
    assert handed_versions() == (text,)


def test_a_version_in_use_is_handed_as_text_with_its_function_s_name() -> None:
    text = version_text()
    VersionsInUse().use(text, compiled(text), "int.__pow__")

    target = load_target("targets.summaries.calls::shifted")
    with (
        _request(target.spec, target.file, {"n": 3}, None) as request,
        os.fdopen(os.dup(request), "rb") as handed,
    ):
        pickle.load(handed)
        pickle.load(handed)
        handed_over = pickle.load(handed)

    assert handed_over == (text,)


def test_each_version_handed_over_is_compiled_into_core_s_table(
    versions: dict[str, VersionInUse],
) -> None:
    install((version_text(REFUSED, "builtins.bin"), version_text()))

    assert list(versions) == [NAME]
    runner = versions[NAME].version
    assert isinstance(runner, VersionRunner)
    assert runner.code.co_filename == FILE
    # the fresh interpreter builds the runner and calls it, so the runner has no process to refuse
    assert runner.home is None
    assert runner(13, 1, 4) == 1


def test_a_runner_told_pyct_s_process_refuses_to_run_there() -> None:
    text = version_text()
    runner = VersionRunner(compiled(text), text, os.getpid())

    assert runner.home == os.getpid()
    with pytest.raises(VersionInPyctProcessError):
        runner(3, 1, 4)


def test_a_version_coming_into_use_or_handed_over_loads_core_s_module_of_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(losses, "load_calls_in_use", lambda: loaded.append("loaded"))
    text = version_text()

    VersionsInUse().use(text, compiled(text), "int.__pow__")
    install((version_text(name="builtins.int.__rpow__"),))

    assert loaded == ["loaded", "loaded"]


@pytest.fixture
def shifts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """`SHIFTS` as a package importable from the path, and its module file."""
    package = tmp_path / "fresh_versions"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "shifts.py").write_text(SHIFTS)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield package / "shifts.py"
    for name in [name for name in sys.modules if name.split(".")[0] == "fresh_versions"]:
        del sys.modules[name]


def ran(isolation: Isolation, tmp_path: Path) -> ExecutionResult:
    """The input ``{"n": 3}`` of `SHIFTS`, its loss sites recorded, where ``isolation`` says."""
    interception = Interception(module="fresh_versions.shifts", cache=tmp_path / "c")
    with intercepting(interception):
        inputs = Inputs(load_target("fresh_versions.shifts::f"), isolation, losses=True)
        return inputs({"n": 3}, None)


def at_the_condition(result: ExecutionResult) -> list[object]:
    return [fork.expression for fork in result.branches if fork.site.line == AFTER]


def test_inputs_in_fresh_interpreters_give_the_records_forked_inputs_give(
    shifts: Path, tmp_path: Path
) -> None:
    text = version_text()
    VersionsInUse().use(text, compiled(text), "int.__pow__")

    forked = ran(Isolation.FORK, tmp_path)
    fresh = ran(Isolation.FRESH, tmp_path)

    assert at_the_condition(fresh) == [CONDITION]
    assert (fresh.branches, fresh.lines, fresh.drops, fresh.failure) == (
        forked.branches,
        forked.lines,
        forked.drops,
        forked.failure,
    )


def test_a_fresh_input_gets_the_call_s_real_answer_when_its_version_does_not_compile(
    shifts: Path, tmp_path: Path, versions: dict[str, VersionInUse]
) -> None:
    runner = VersionRunner(compiled(version_text()), version_text(REFUSED), os.getpid())
    losses.load_calls_in_use()
    versions[NAME] = VersionInUse(runner)

    result = ran(Isolation.FRESH, tmp_path)

    assert result.failure is None
    assert (at_the_condition(result), result.drops) == ([], ())
    [lost] = [each for each in result.losses if (each.site.line, each.site.col) == SITE]
    assert [each.value for each in lost.changed] == ["3"]
