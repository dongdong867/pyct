"""Acceptance tests for a watched call that answered None or an object: its downgrade is a note
(`Downgrade.not_plain`), so the run makes the inputs, the forks, the sources and the losses it
would make without it.

Each test spawns ``pyct run`` on a target written under ``tmp_path``, without the LLM.
"""

from pathlib import Path

from tests.acceptance.harness import input_lines, run_pyct, summary_line

# code outside the target's package, which pyct cannot see inside
OUTSIDE = """\
def apply(s, f):
    f(s)
    return 7


def plain(s):
    return len(str.strip(s))
"""


def ran(
    tmp_path: Path, source: str, args: str
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """``pyct run app.m::f`` on ``source``: its input lines and its summary line."""
    (tmp_path / "outside.py").write_text(OUTSIDE)
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("")
    (tmp_path / "app" / "m.py").write_text(source)
    result = run_pyct("app.m::f", "--args", args, env={"PYTHONPATH": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    return input_lines(result.stdout), summary_line(result.stdout)


def uncovered(summary: dict[str, object]) -> list[int]:
    return [line for lines in summary["uncovered"].values() for line in lines]  # pyrefly: ignore[missing-attribute]


def calls_in_the_sources(summary: dict[str, object]) -> list[object]:
    """The call each source of each missed line names."""
    return [
        source.get("call")
        for entry in summary["why_uncovered"]  # pyrefly: ignore[not-iterable]
        for source in entry.get("sources", ())
    ]


# a walk of a dict whose keys the solver chooses, past a call that answers None on each key
WALKS = """\
import re


def f(d: dict[str, int]) -> str:
    for k in d:
        m = re.match("x", k)
        if k == "admin":
            return "hit"
    return "no"
"""


def test_a_call_that_answered_none_leaves_the_walk_s_keys_to_choose(tmp_path: Path) -> None:
    inputs, summary = ran(tmp_path, WALKS, '{"d": {"a": 1}}')

    assert uncovered(summary) == []
    assert len(inputs) == 2


# the inner call answers None inside a call that loses the value itself
CALLS_BACK = """\
import re

import outside


def inner(s: str) -> object:
    return re.match("zz", s)


def f(s: str) -> str:
    n = outside.apply(s, inner)
    if n > 100:
        return "big"
    return "small"
"""


def test_a_call_around_one_that_answered_none_keeps_its_loss(tmp_path: Path) -> None:
    _, summary = ran(tmp_path, CALLS_BACK, '{"s": "a"}')

    assert "outside.apply" in calls_in_the_sources(summary)


# a call that answers None reads the value a call before it lost
HIDES = """\
import re

import outside


def f(s: str) -> str:
    n = outside.plain(s)
    m = re.match("zz", s[n:])
    if m is None:
        return "no"
    return "yes"
"""


def test_the_source_behind_a_call_that_answered_none_is_named(tmp_path: Path) -> None:
    _, summary = ran(tmp_path, HIDES, '{"s": "a"}')

    assert calls_in_the_sources(summary) == ["outside.plain", "re.match"]


# objects of the target's own classes, which hold the value two levels down
WRAPS = """\
class Reader:
    def __init__(self, text: str) -> None:
        self.text = text


class Parser:
    def __init__(self, s: str) -> None:
        self.reader = Reader(s)


def f(s: str) -> str:
    p = Parser(s)
    if p.reader.text == "go":
        return "go"
    return "stop"
"""


def test_an_object_that_holds_the_value_deeper_down_is_no_loss(tmp_path: Path) -> None:
    inputs, summary = ran(tmp_path, WRAPS, '{"s": "a"}')

    assert [line["downgrades"] for line in inputs] == [[]] * len(inputs)
    assert uncovered(summary) == []
