"""Whether the code that made a call tests its answer, read from the source at the call's site."""

from pathlib import Path

import pytest

from pyct.core.foundation.branch import Site
from pyct.results.source_files import SourceFiles
from pyct.run.tested_answers import is_tested


def read_as(tmp_path: Path, body: str) -> bool:
    """Whether the first ``find(s)`` written in ``body``, a function's, is tested."""
    source = "def f(s):\n" + "".join(f"    {line}\n" for line in body.splitlines())
    path = tmp_path / "t.py"
    path.write_text(source)
    lines = source.splitlines()
    line = next(number for number, each in enumerate(lines, start=1) if "find(s)" in each)
    site = Site(str(path), line, lines[line - 1].index("find(s)"))
    return is_tested(site, "find", SourceFiles())


@pytest.mark.parametrize(
    "body",
    [
        "if find(s):\n    pass",
        "while find(s):\n    pass",
        "assert find(s)",
        "return not find(s)",
        "return find(s) or s",
        "return s and find(s) or s",
        "return 1 if find(s) else 2",
        "return [c for c in s if find(s)]",
        "return find(s) is None",
        "return None != find(s)",
        "if (m := find(s)):\n    pass",
        "return (m := find(s)) is None",
        "m = find(s)\nif m:\n    pass",
        "m = find(s)\nif s and not m:\n    pass",
        "m = find(s)\nreturn m is not None",
        "m: object = find(s)\nwhile m:\n    pass",
        "if (m := find(s)) and s:\n    pass",
        "(m := find(s))\nif m:\n    pass",
    ],
)
def test_an_answer_the_calling_function_tests(tmp_path: Path, body: str) -> None:
    assert read_as(tmp_path, body)


@pytest.mark.parametrize(
    "body",
    [
        "return find(s)",
        "find(s).close()",
        "return s or find(s)",
        "m = find(s)\nreturn m",
        "m = find(s)\nif m.group():\n    pass",
        "m = find(s)\nif other:\n    return m",
        "a = b = find(s)\nif a:\n    pass",
        "return find(s) == 1",
        "if len(find(s)):\n    pass",
    ],
)
def test_an_answer_the_calling_function_does_not_test(tmp_path: Path, body: str) -> None:
    assert not read_as(tmp_path, body)


def test_a_call_of_two_at_one_column_is_told_by_the_name_of_its_callee(tmp_path: Path) -> None:
    path = tmp_path / "t.py"
    path.write_text("def f(s):\n    if make(s).match(s):\n        pass\n")

    assert is_tested(Site(str(path), 2, 7), "make(s).match", SourceFiles())
    assert not is_tested(Site(str(path), 2, 7), "make", SourceFiles())


def test_a_source_that_does_not_read_is_not_tested(tmp_path: Path) -> None:
    assert not is_tested(Site(str(tmp_path / "gone.py"), 1, 0), "find", SourceFiles())
