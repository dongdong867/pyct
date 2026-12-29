"""A rewrites request names the function whose code it shows, and says when that function's
parameters hold the input's values, whoever called it; it says which parameters an answer can
set."""

import sys
from pathlib import Path

import pytest

from pyct.llm.rewrites import request_text
from pyct.results.llm_asks import AskCost, Unanswered, Why
from tests.acceptance.llm_rewrites import (
    FakeRewrites,
    one_thread,  # noqa: F401
    run_rewrites,
)
from tests.unit.run.test_rewrites import LONG

SHOWN = """
import dataclasses
import re


def first_word(s):
    found = re.match(r"[a-z]+", s)
    return found.group() if found else None


class Till:
    def __init__(self, s):
        self.empty = False
        if s is None:
            self.empty = True


class Sub(Till):
    pass


class Label(Till):
    def __init__(self, s):
        super().__init__(first_word(s))


class Newed:
    def __new__(cls, s):
        if s is None:
            return None
        return super().__new__(cls)


@dataclasses.dataclass
class Data:
    s: str

    def __post_init__(self):
        if self.s is None:
            self.s = ""


def label(s, again):
    if s is None:
        return "none"
    if again:
        return label(first_word(s), False)
    return s


def helped(s):
    return shown(first_word(s))


def shown(s):
    if s is None:
        return "none"
    return s


small = lambda s: str(
    s.strip()
    if float(s) == 1e-30
    else s
)


def split(s, sep=None):
    if sep is None:
        return s.split()
    return s.split(sep)


def looped(value, n):
    count = 0
    while count < n:
        count += 1
    if value is None:
        return 0
    return 1
"""
# what a request says of the parameters of the function it shows
WHOSE = (
    "Its parameters hold the input's values only when pyct's own call with the input runs it"
    " directly. When another function calls it, or it calls itself, they hold what that call"
    " passes, which can be None or of another type, even under the same name:"
)


@pytest.fixture(autouse=True)
def _shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "code_shown.py").write_text(SHOWN)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "code_shown", raising=False)


def first_request(name: str, seed: dict[str, object]) -> str:
    """The text of the first request the run on ``name`` from ``seed`` asks with."""
    provider = FakeRewrites(["impossible"])
    run_rewrites(f"code_shown::{name}", seed, provider)
    return request_text(provider.requests[0])


@pytest.mark.parametrize(
    ("name", "seed", "function", "first"),
    [
        ("Till", {"s": "a"}, "Till.__init__", "def __init__(self, s):"),
        # the input's own call runs the inherited constructor
        ("Sub", {"s": "a"}, "Till.__init__", "def __init__(self, s):"),
        # another function, Label's own constructor, calls it
        ("Label", {"s": "a"}, "Till.__init__", "def __init__(self, s):"),
        ("Newed", {"s": "a"}, "Newed.__new__", "def __new__(cls, s):"),
        ("Data", {"s": "a"}, "Data.__post_init__", "def __post_init__(self):"),
        ("label", {"s": "a", "again": True}, "label", "def label(s, again):"),
        ("helped", {"s": "a"}, "shown", "def shown(s):"),
    ],
)
def test_a_request_names_the_function_that_holds_the_condition_beside_the_tested_one(
    name: str, seed: dict[str, object], function: str, first: str
) -> None:
    text = first_request(name, seed)

    assert text.startswith(f"pyct tests the Python function `{name}` by running it on inputs ")
    heading = f"The code of `{function}`, which holds the condition. {WHOSE}"
    assert f"\n{heading}\n```python\n{first}\n" in text


def test_a_request_about_a_lambda_s_condition_names_no_function() -> None:
    text = first_request("small", {"s": "0"})

    assert "\nThe code around the condition:\n```python\n" in text
    assert "which holds the condition" not in text


def test_a_request_says_a_parameter_the_input_leaves_out_stays_at_its_default() -> None:
    text = first_request("split", {"s": "a b"})

    said = (
        "An answer can read and set only parameters in the input above. Any other parameter of the"
        " tested function is left out of the call, and keeps any default it has."
    )
    assert ": sep is None\nWanted side: false" in text
    assert 0 < text.index('\ns = "a b"\n') < text.index(said)
    assert "\nsep = " not in text


def test_a_parameter_tested_for_none_is_asked_about_once_in_the_whole_run() -> None:
    seed = {"value": "a", "n": 0}
    unanswered = FakeRewrites([Unanswered(Why.TIMED_OUT, "timed out", AskCost(1))])
    impossible = FakeRewrites(["impossible"])

    run_rewrites("code_shown::looped", seed, unanswered, LONG)
    run_rewrites("code_shown::looped", seed, impossible, LONG)

    # an ask with no answer ends its moment's tries, so more asks than one come of later moments
    assert len(unanswered.requests) > 1
    [request] = impossible.requests
    assert (request.condition.text, request.condition.side) == ("value is None", True)
    assert request.answer == "no fork"
