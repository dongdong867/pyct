"""Acceptance tests for a watched call that answered None or an object: ``--llm rewrites`` asks
about it by its call's name, ``--llm summaries`` keeps the line, and a later plain answer of the
same function is still asked about under the function's name.

Each test spawns ``pyct run`` with a stub model on localhost.
"""

from pathlib import Path
from typing import cast

import pytest

from tests.acceptance.harness import run_pyct
from tests.acceptance.llm_stub import (
    KEY_VARIABLES,
    Stub,
    llm_env,
    llm_lines,
    llm_run,
    serving,
)

REGEX = "targets.why.regex::matches"
NAMED = "targets.why.named_or_not"


def asked(stub_received: list[object]) -> str:
    """The request texts the stub got, joined."""
    return "\n".join(str(each) for each in stub_received)


# record-a-loss-when-a-watched-call-answers-an-object, as PYCT-60 asks about one by its call
@pytest.mark.parametrize("seed", ["x", "ab"])
def test_rewrites_ask_about_the_call_by_its_name(tmp_path: Path, seed: str) -> None:
    with serving(Stub()) as stub:
        result = llm_run(
            stub.port, tmp_path, "--args", f'{{"s": "{seed}"}}', "--llm", "rewrites", target=REGEX
        )

    assert result.returncode == 0, result.stderr
    [request] = stub.received
    [message] = cast("list[dict[str, str]]", request.body["input"])
    assert "does not follow the call re.match('a+b', _)" in message["content"]


@pytest.mark.parametrize("tools", ["summaries", "all"])
def test_summaries_still_ask_about_the_line(tmp_path: Path, tools: str) -> None:
    with serving(Stub()) as stub:
        result = llm_run(stub.port, tmp_path, "--args", '{"s": "x"}', "--llm", tools, target=REGEX)

    assert result.returncode == 0, result.stderr
    assert "Condition at targets.why.regex:6:7: m is None" in asked(list(stub.received))
    assert any(line.startswith("llm: summary for ") for line in llm_lines(result.stderr))


@pytest.mark.parametrize(
    ("function", "seed", "asks"),
    [
        # the None is asked about by its call before any input gave a str
        pytest.param("none_first", '{"s": "\\u0000"}', 2, id="None first"),
        pytest.param("str_first", '{"s": "a"}', 1, id="a str first"),
    ],
)
def test_a_function_that_answered_none_and_a_str_is_asked_about_under_its_name(
    tmp_path: Path, function: str, seed: str, asks: int
) -> None:
    with serving(Stub()) as stub:
        result = llm_run(
            stub.port, tmp_path, "--args", seed, "--llm", "rewrites", target=f"{NAMED}::{function}"
        )

    assert result.returncode == 0, result.stderr
    assert len(stub.received) == asks
    request = str(stub.received[-1].body)
    assert "unicodedata.name" in request
    # only the calls that answered plain data are shown
    assert "-> None" not in request
    lines = llm_lines(result.stderr)
    assert not any("unicodedata.name skipped" in line for line in lines)
    skipped = [line for line in lines if "unicodedata.name(_, None) skipped" in line]
    assert skipped == (
        ["llm: version of unicodedata.name(_, None) skipped: the function also gave a plain answer"]
        if asks == 1
        else []
    )


# a function outside the target's package that adds to its list past pyct
HELPER = """\
def grow(items, other):
    list.append(items, 0)
    return 7
"""
# the seed passes a value JSON cannot hold, and the flip of `n == 5` passes one it can
GROWS = """\
import helper


def run(xs: list[int], n: int) -> str:
    if n == 5:
        other = 1
    else:
        other = object()
    if helper.grow(xs, other) == 8:
        return "never"
    return "grown"
"""


def test_a_function_whose_first_run_kept_no_values_is_asked_about_once_one_does(
    tmp_path: Path,
) -> None:
    (tmp_path / "helper.py").write_text(HELPER)
    (tmp_path / "grows").mkdir()
    (tmp_path / "grows" / "__init__.py").write_text("")
    (tmp_path / "grows" / "app.py").write_text(GROWS)
    with serving(Stub()) as stub:
        env = {**llm_env(tmp_path / "cache", stub.port), "PYTHONPATH": str(tmp_path)}
        result = run_pyct(
            "grows.app::run",
            "--args",
            '{"xs": [1], "n": 0}',
            "--llm",
            "rewrites",
            unset=KEY_VARIABLES,
            env=env,
        )

    assert result.returncode == 0, result.stderr
    assert len(stub.received) == 1
    assert "grow([1], 1) -> 7" in str(stub.received[0].body)
    assert not any("helper.grow skipped" in line for line in llm_lines(result.stderr))
