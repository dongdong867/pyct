"""The tool ``--llm rewrites`` switches on writes the request text from a SummaryRequest, asks for
the called function's version, and reads the reply's last code block."""

import dataclasses
from dataclasses import dataclass, field

from pyct.config.llm import DEFAULT_LIMIT
from pyct.llm.connection import Connection
from pyct.llm.summaries import REWRITES, LlmSummaries, request_text
from pyct.llm.tool import Tool
from pyct.results.llm_asks import AskCost, Reply, Unanswered, Why
from pyct.run.summaries import SummaryReply, SummaryRequest
from tests.acceptance.llm_stub import NO_RECORDING

REQUEST = SummaryRequest(
    place="m:3:8",
    function="builtins.int.__pow__",
    source=None,
    calls=("int.__pow__(3, 1, 4) -> 3", "int.__pow__(6, 1, 4) -> 2"),
)
COST = AskCost(1, 10, 2, 0.5)
HANDED = dataclasses.replace(COST, tokens_left=DEFAULT_LIMIT - 12)
VERSION = "def p(self, other, mod=None):\n    return self ** other % mod\n"


@dataclass
class Answering:
    answer: Reply | Unanswered
    asked: list[tuple[Tool, str, str]] = field(default_factory=list)

    def call(self, tool: Tool, place: str, attempt: int, text: str) -> Reply | Unanswered:
        self.asked.append((tool, place, text))
        return self.answer


def test_a_request_that_holds_runs_back_says_pyct_checks_the_version_on_them_too() -> None:
    text = request_text(dataclasses.replace(REQUEST, not_shown=1))

    assert (
        "pyct checks the version on the function's recorded calls, the ones shown below and ones"
        " this request does not show, so a version that only writes down the calls shown can"
        " fail. Then it checks that it can follow the answer the version gives."
    ) in text


def test_a_request_says_each_parameter_keeps_the_real_function_s_name() -> None:
    request = dataclasses.replace(
        REQUEST, function="re.split", calls=('re.split(",", "a,b") -> ["a", "b"]',)
    )

    assert (
        "A parameter the real function lets a call pass by keyword keeps the real function's name,"
        " since a recorded call, or a later one, may pass it that way."
    ) in request_text(request)


def test_a_rewrites_ask_asks_about_the_function_and_reads_the_last_code_block() -> None:
    caller = Answering(Reply(f"Sure:\n```python\n{VERSION}```\n", COST))

    reply = LlmSummaries(Connection(caller, NO_RECORDING)).summarize(REQUEST)

    assert reply == SummaryReply(VERSION, HANDED)
    assert caller.asked == [(REWRITES, "m:3:8", request_text(REQUEST))]
    assert (REWRITES.name, REWRITES.out_tokens) == ("rewrites", 6000)


def test_a_reply_with_no_code_block_is_ignored() -> None:
    caller = Answering(Reply("the answer is n % 4", COST))

    reply = LlmSummaries(Connection(caller, NO_RECORDING)).summarize(REQUEST)

    assert reply == SummaryReply("", HANDED, ignored="no code block")


def test_an_ask_with_no_answer_comes_back_as_it_is() -> None:
    skipped = Unanswered(Why.PROVIDER, "provider error", COST)

    reply = LlmSummaries(Connection(Answering(skipped), NO_RECORDING)).summarize(REQUEST)

    assert isinstance(reply, Unanswered)
    assert reply.why is Why.PROVIDER
