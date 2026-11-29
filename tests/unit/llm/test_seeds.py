"""The seeds tool writes the request text from a SeedRequest and reads the reply's array."""

import dataclasses
from dataclasses import dataclass, field

from pyct.config.goal import Goal
from pyct.config.llm import DEFAULT_LIMIT
from pyct.llm.connection import Connection
from pyct.llm.seeds import SEED_FORM, SEEDS, LlmSeeds, request_text
from pyct.llm.tool import Tool
from pyct.results.llm_asks import AskCost, Reply, Unanswered, Why
from pyct.run.llm_seeds import SeedReply, SeedRequest
from tests.acceptance.llm_stub import NO_RECORDING

REQUEST = SeedRequest(
    place="targets.llm.seeds::f",
    code="# targets.llm.seeds.f\ndef f(x: int):\n    return sign(x)\n\n# targets.llm.helpers.sign\n"
    "def sign(x: int) -> int:\n    return 0",
    signature="(x: int)",
    seeds=('{"x": <int>}',),
)
COST = AskCost(1, 10, 2, 0.5)
# the cost as the connection hands it on, with the tokens the run has left
HANDED = dataclasses.replace(COST, tokens_left=DEFAULT_LIMIT - 12)


@dataclass
class Answering:
    answer: Reply | Unanswered
    asked: list[tuple[Tool, str, str]] = field(default_factory=list)

    def call(self, tool: Tool, place: str, attempt: int, text: str) -> Reply | Unanswered:
        self.asked.append((tool, place, text))
        return self.answer


def test_the_request_holds_the_code_the_signature_the_seeds_the_goal_and_the_form() -> None:
    text = request_text(REQUEST)

    assert REQUEST.code in text
    assert "Signature: (x: int)" in text
    assert (
        "The shapes of the user's seeds, which already run, one per line. Each value is written"
        " as its type, such as <int>, a plain dict as {<str>: V} and a list as [V | W], each"
        ' kind of item once; an object\'s "__args__" keeps each item in its place:'
        '\n{"x": <int>}\n\n'
    ) in text
    assert "Goal: coverage." in text
    assert SEED_FORM in text
    assert "JSON array of at most 10 seed objects" in text


def test_the_classes_section_says_a_class_is_written_as_its_heading_writes_it() -> None:
    listed = dataclasses.replace(REQUEST, classes="# m::Point\nclass Point:")

    assert (
        "```\n\nThe classes of the function's folder, each under a heading that writes its name"
        ' as a seed\'s "__class__" writes it:\n```python\n# m::Point\nclass Point:\n```\n\n'
    ) in request_text(listed)
    assert "heading" not in request_text(REQUEST)
    assert '"__class__": "module::QualifiedName"' in SEED_FORM


def test_a_request_with_no_seeds_of_the_user_s_quotes_none() -> None:
    text = request_text(SeedRequest("m::f", "def f(x): pass", "(x)", (), goal=Goal.BUGS))

    assert "user's seeds" not in text
    assert "Goal: bugs." in text


def test_a_seeds_ask_asks_about_the_target_s_spec_with_the_request_text() -> None:
    caller = Answering(Reply('[{"x": 1234}, {"x": 7}]', COST))

    reply = LlmSeeds(Connection(caller, NO_RECORDING)).seeds(REQUEST)

    assert reply == SeedReply(('{"x": 1234}', '{"x": 7}'), HANDED)
    assert caller.asked == [(SEEDS, "targets.llm.seeds::f", request_text(REQUEST))]


def test_a_reply_with_no_array_is_ignored() -> None:
    connection = Connection(Answering(Reply("x should be 1234", COST)), NO_RECORDING)

    reply = LlmSeeds(connection).seeds(REQUEST)

    assert reply == SeedReply((), HANDED, ignored="no JSON array pyct can read in the reply")


# llm-seeds-reply-literal
def test_a_reply_in_python_literal_syntax_gives_its_seeds() -> None:
    connection = Connection(Answering(Reply("[{'x': 1234}, {'x': None},]", COST)), NO_RECORDING)

    reply = LlmSeeds(connection).seeds(REQUEST)

    assert reply == SeedReply(('{"x": 1234}', '{"x": null}'), HANDED)


def test_an_ask_with_no_reply_is_handed_back() -> None:
    unanswered = Unanswered(Why.TIMED_OUT, "no reply in 30 s", AskCost(1, seconds=0.5))

    handed = LlmSeeds(Connection(Answering(unanswered), NO_RECORDING)).seeds(REQUEST)

    assert handed == dataclasses.replace(
        unanswered, cost=dataclasses.replace(unanswered.cost, tokens_left=DEFAULT_LIMIT)
    )
