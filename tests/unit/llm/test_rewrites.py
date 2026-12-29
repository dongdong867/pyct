"""The tool ``--llm summaries`` switches on writes the request text from a RewriteRequest and hands
the reply back as it came, asking about the condition's site."""

import dataclasses
import re
from dataclasses import dataclass, field

import pytest

from pyct.config.llm import DEFAULT_LIMIT
from pyct.llm.connection import Connection
from pyct.llm.rewrites import (
    SOLVER_HANDLES,
    SUMMARIES,
    TIGHT,
    LlmRewrites,
    request_text,
)
from pyct.llm.tool import Tool
from pyct.results.llm_asks import AskCost, Reply, Unanswered, Why
from pyct.rewrite.condition import FORM, IMPOSSIBLE_FORM
from pyct.rewrite.number import NUMBER_FORM
from pyct.rewrite.provider import EarlierTry, RewriteReply, RewriteRequest, Side
from pyct.rewrite.request import HOLDS_OBJECT
from tests.acceptance.llm_stub import NO_RECORDING

REQUEST = RewriteRequest(
    tested="negative",
    place="m:3:11",
    condition=Side("float(s) == -1e-30", True),
    earlier=(Side('s.startswith("-")', True),),
    function="negative",
    code='def negative(s):\n    if s.startswith("-"):\n        if float(s) == -1e-30:',
    args=(("s", '"-1"'),),
    answer="timeout",
)
COST = AskCost(1, 10, 2, 0.5)
HANDED = dataclasses.replace(COST, tokens_left=DEFAULT_LIMIT - 12)


@dataclass
class Answering:
    answer: Reply | Unanswered
    asked: list[tuple[Tool, str, str]] = field(default_factory=list)

    def call(self, tool: Tool, place: str, attempt: int, text: str) -> Reply | Unanswered:
        self.asked.append((tool, place, text))
        return self.answer


def test_the_request_holds_the_condition_its_path_the_code_the_input_and_the_form() -> None:
    text = request_text(REQUEST)

    assert text.startswith("pyct tests the Python function `negative` by running it on inputs ")
    assert "could not answer for the condition below." in text
    assert "Condition at m:3:11: float(s) == -1e-30\nWanted side: true" in text
    assert 'nearest last:\ns.startswith("-"): true' in text
    assert REQUEST.code in text
    assert (
        "each value as JSON, or as Python writes it when JSON cannot hold it, an object as"
        " <Name object, built from ARGS>, ARGS the arguments pyct builds it from, or as"
        " <Name object>, and a value that holds an object inside a list, tuple or dict as"
        ' <holds an object>:\ns = "-1"'
    ) in text
    assert "The solver's answer for the condition: timeout" in text
    assert "earlier rewrites" not in text
    assert text.endswith(f"{FORM}\n\n{NUMBER_FORM}\n\n{IMPOSSIBLE_FORM}")


# llm-rewrite-when-the-solver-gives-up
def test_a_request_offers_an_expression_a_new_number_and_impossible() -> None:
    text = request_text(REQUEST)

    assert "or a new number with the parameters built from it" in text
    assert "Answer with one of three forms, and nothing else. The first form is one" in text
    assert "The second form is a new integer" in NUMBER_FORM
    assert "The third form is the word impossible, alone" in IMPOSSIBLE_FORM
    # None may meet a condition no answer gives it to, so the word is about an answer's inputs
    assert "no input the other two forms can give takes the wanted side" in IMPOSSIBLE_FORM


def test_a_request_offers_two_forms_when_a_parameter_is_named_impossible() -> None:
    text = request_text(dataclasses.replace(REQUEST, args=(("impossible", "false"),)))

    assert "Answer with one of two forms, and nothing else. The first form is one" in text
    assert text.endswith(f"{FORM}\n\n{NUMBER_FORM}")
    assert "third form" not in text


SLOW_TRY = EarlierTry("float(s) == -1e-30", "the solver answered timeout", solver_gave_up=True)
OTHER_SIDE_TRY = EarlierTry('s == "-1e-29"', 'the input {"s": "-1e-29"} took the other side')


@pytest.mark.parametrize("answer", ["timeout", "no fork"])
@pytest.mark.parametrize("tries", [(), (SLOW_TRY,)], ids=["first", "retry"])
def test_a_request_tells_the_tested_function_s_parameters_from_those_of_the_code_it_shows(
    answer: str, tries: tuple[EarlierTry, ...]
) -> None:
    text = request_text(dataclasses.replace(REQUEST, answer=answer, tries=tries))

    assert (
        "The code of `negative`, which holds the condition. Its parameters hold the input's values"
        " only when pyct's own call with the input runs it directly. When another function calls"
        " it, or it calls itself, they hold what that call passes, which can be None or of another"
        f" type, even under the same name:\n```python\n{REQUEST.code}\n```"
    ) in text
    assert "Write an expression on the tested function's parameters" in text
    assert "is one Python expression: a condition on the tested function's parameters" in text


@pytest.mark.parametrize(
    "request_made",
    [
        REQUEST,
        dataclasses.replace(REQUEST, answer="no fork"),
        dataclasses.replace(REQUEST, args=(("self", "<Till object>"), ("s", '"-1"'))),
        dataclasses.replace(REQUEST, args=(("s", '"-1"'), ("o", HOLDS_OBJECT)), holders=("o",)),
    ],
    ids=["given up", "no fork", "self", "holder"],
)
def test_a_request_says_below_its_input_how_the_input_s_types_can_change(
    request_made: RewriteRequest,
) -> None:
    text = request_text(request_made)

    said = (
        "Each parameter in the input above keeps its value's type, unless you build it from a new"
        " number, which gives an int, float, str or bool. No answer turns one of these parameters"
        " into None. A value the code computes, such as one a function passes to another or to"
        " itself, can still be None or of another type."
    )
    name, value = request_made.args[-1]
    assert 0 < text.index(f"\n{name} = {value}") < text.index(said)


def test_a_request_lets_an_answer_set_only_its_input_s_parameters_and_not_a_holder() -> None:
    args = (("s", '"-1"'), ("o", HOLDS_OBJECT))
    text = request_text(dataclasses.replace(REQUEST, args=args, holders=("o",)))

    only = "An answer can read and set only parameters in the input above."
    assert 0 < text.index(f"\no = {HOLDS_OBJECT}") < text.index("may not read") < text.index(only)


def test_a_request_with_no_function_to_name_shows_the_code_around_the_condition() -> None:
    text = request_text(dataclasses.replace(REQUEST, function=None))

    assert f"\n\nThe code around the condition:\n```python\n{REQUEST.code}\n```" in text
    assert "which holds the condition" not in text


# llm-rewrite-when-the-solver-gives-up
def test_a_request_leaves_a_value_free_only_where_every_value_meets_the_condition() -> None:
    text = request_text(REQUEST)

    assert TIGHT in text
    assert "Leave a value free only where every value it allows meets the condition" in TIGHT
    assert "widest" not in text


# what a request says of how many inputs its answer allows
MANY_INPUTS = "the answer should allow many inputs, not one"
# the words a line that offers a fixed value as an answer would use, however it is put
FIXED = re.compile(
    r"\b(fix(es|ed)?|concrete|constant|exact|specific|single|only one|one (value|input))\b"
    r"|\bno (new )?number\b",
    re.IGNORECASE,
)


@pytest.mark.parametrize("answer", ["timeout", "unknown", "unsat", "no fork"])
@pytest.mark.parametrize(
    "tries",
    [(), (SLOW_TRY,), (OTHER_SIDE_TRY,), (SLOW_TRY, OTHER_SIDE_TRY)],
    ids=["first", "too slow", "other side", "both"],
)
def test_a_request_asks_for_many_inputs_and_never_for_a_fixed_value(
    answer: str, tries: tuple[EarlierTry, ...]
) -> None:
    text = request_text(dataclasses.replace(REQUEST, answer=answer, tries=tries))

    # the bound on the condition comes first, and the many inputs stay within it
    bound, _, after = text.partition("never wider than the condition")
    assert MANY_INPUTS in after and MANY_INPUTS not in bound
    assert "Each different number must build a different input" in text
    assert '`value = str(n) + "@x"`' in text

    # no line offers a fixed value, in words or as an example that sets a name equal to one
    examples = re.findall(r"`[^`]+`", text.replace(f"```python\n{REQUEST.code}\n```", ""))
    assert FIXED.findall(text) == []
    assert [example for example in examples if "==" in example] == []

    # no line is against a string multiplied by the number
    assert re.findall(r"multipl\w*|repeat\w*|\* n\b", text) == []


def test_the_request_names_the_parameters_a_rewrite_may_not_read() -> None:
    request = dataclasses.replace(REQUEST, holders=("o", "l"))

    assert "may not read" not in request_text(REQUEST)
    assert (
        's = "-1"\n\nParameters your condition may not read, since each holds an object inside a'
        " list, tuple or dict: o, l" in request_text(request)
    )


# llm-rewrite-object-fields-request-shows-a-seed-named-object
def test_the_form_lets_a_condition_read_self_and_an_object_s_fields_only() -> None:
    text = request_text(REQUEST)

    assert "a method's self among them" in text
    assert "a field of a parameter that is an object, written order.code, one level deep" in text
    assert "never the object whole and never its methods" in text
    assert "no self" not in text


def test_a_retry_s_request_holds_each_earlier_try_and_why_it_failed() -> None:
    tried = (EarlierTry('s == "1e-29"', 'the input {"s": "1e-29"} took the other side'),)
    request = dataclasses.replace(REQUEST, earlier=(), tries=tried)

    text = request_text(request)

    assert 's == "1e-29"  ->  the input {"s": "1e-29"} took the other side' in text
    assert "before it" not in text


# llm-rewrite-when-the-solver-gives-up
@pytest.mark.parametrize("answer", ["timeout", "unknown"])
def test_a_retry_after_the_solver_gave_up_asks_for_a_tighter_condition(answer: str) -> None:
    slow = EarlierTry("float(s) == -1e-30", f"the solver answered {answer}", solver_gave_up=True)
    tried = (slow, OTHER_SIDE_TRY)

    text = request_text(dataclasses.replace(REQUEST, tries=tried))

    assert TIGHT in text
    assert SOLVER_HANDLES in text
    assert (
        "The solver was too slow on an earlier answer of yours, so write a tighter condition it"
        " can answer, such as `n > 10**30` with `s = str(n)`."
    ) in text


# llm-rewrite-when-the-solver-gives-up
@pytest.mark.parametrize("tries", [(), (OTHER_SIDE_TRY,)], ids=["first", "other side"])
def test_a_request_with_no_try_the_solver_gave_up_on_says_nothing_of_a_slow_answer(
    tries: tuple[EarlierTry, ...],
) -> None:
    text = request_text(dataclasses.replace(REQUEST, tries=tries))

    assert TIGHT in text
    assert SOLVER_HANDLES in text
    assert "too slow" not in text


FIXED_SAID = (
    "Your last answer works, but it allows one input only. Write a different one that allows many"
    " inputs, all of them taking the wanted side."
)


@pytest.mark.parametrize("answer", ["timeout", "unknown", "unsat", "no fork"])
@pytest.mark.parametrize("before", [(), (SLOW_TRY,)], ids=["alone", "after a slow one"])
def test_a_request_after_a_fixed_answer_says_so_and_shows_no_fixed_value(
    answer: str, before: tuple[EarlierTry, ...]
) -> None:
    fixed = EarlierTry('s == "-1e-30"', "it holds for one input only", fixed=True)
    text = request_text(dataclasses.replace(REQUEST, answer=answer, tries=(*before, fixed)))

    assert FIXED_SAID in text
    assert ("too slow" in text) is bool(before)
    # the answer is listed with what was wrong with it, and nothing else offers a fixed value
    listed = 's == "-1e-30"  ->  it holds for one input only'
    assert "what was wrong with each:\n" in text
    rest = text.replace(FIXED_SAID, "").replace(listed, "")
    assert listed in text
    assert FIXED.findall(rest) == []
    assert '"-1e-30"' not in rest


def test_a_request_with_no_fixed_answer_says_nothing_of_one() -> None:
    tried = (SLOW_TRY, OTHER_SIDE_TRY)

    assert FIXED_SAID not in request_text(REQUEST)
    assert FIXED_SAID not in request_text(dataclasses.replace(REQUEST, tries=tried))


# what a request says once the solver answered unsat for the condition on the input's path
OTHER_PATH = (
    "The input's path cannot reach the wanted side as it stands. Write an expression whose"
    " inputs reach it along another path, one you read from the code."
)


# llm-rewrite-when-the-solver-gives-up-asks-about-a-condition-that-is-unsat
def test_an_unsat_request_asks_for_another_path() -> None:
    unsat = dataclasses.replace(REQUEST, answer="unsat")

    assert OTHER_PATH in request_text(unsat)
    assert OTHER_PATH not in request_text(REQUEST)


# what the request says once a value or a reason it shows writes a plain dict's escaped key
ESCAPE_SAID = 'A dict key shown as "!__class__" is the key "__class__" the code reads'


def test_a_request_whose_input_writes_an_escaped_key_says_how_the_code_reads_it() -> None:
    escaped = dataclasses.replace(REQUEST, args=(("d", '{"a": 1, "!__class__": 0}'),))

    assert ESCAPE_SAID not in request_text(REQUEST)
    assert f'd = {{"a": 1, "!__class__": 0}}\n{ESCAPE_SAID}' in request_text(escaped)


def test_a_request_whose_earlier_try_writes_an_escaped_key_says_how_the_code_reads_it() -> None:
    reason = 'the input {"d": {"!!__class__": 0}} took the other side'
    tried = dataclasses.replace(REQUEST, tries=(EarlierTry('d["a"] == 1', reason),))

    assert ESCAPE_SAID in request_text(tried)


def test_a_summaries_ask_asks_about_the_site_and_hands_the_reply_back() -> None:
    caller = Answering(Reply('s == "-1e-30"', COST))

    reply = LlmRewrites(Connection(caller, NO_RECORDING)).rewrite(REQUEST)

    assert reply == RewriteReply('s == "-1e-30"', HANDED)
    assert caller.asked == [(SUMMARIES, "m:3:11", request_text(REQUEST))]
    assert (SUMMARIES.name, SUMMARIES.out_tokens) == ("summaries", 6000)


def test_an_ask_with_no_answer_comes_back_as_it_is() -> None:
    skipped = Unanswered(Why.PROVIDER, "provider error", COST)

    reply = LlmRewrites(Connection(Answering(skipped), NO_RECORDING)).rewrite(REQUEST)

    assert isinstance(reply, Unanswered)
    assert reply.why is Why.PROVIDER


# what a no-fork request says in place of the solver's answer
NOT_FOLLOWED = "pyct does not follow the value the condition below reads"


# llm-rewrite-no-fork-request
def test_a_no_fork_request_says_pyct_does_not_follow_the_value_and_asks_for_another_path() -> None:
    text = request_text(dataclasses.replace(REQUEST, answer="no fork"))

    assert NOT_FOLLOWED in text
    assert "could not answer" not in text
    assert "The solver's answer" not in text
    assert 'each in its own function\'s names, nearest last:\ns.startswith("-"): true' in text
    assert "An input that ran the condition, each value as JSON" in text
    assert OTHER_PATH in text
    assert NOT_FOLLOWED not in request_text(REQUEST)


# llm-rewrite-when-the-solver-gives-up
def test_an_unsat_request_opens_with_what_the_solver_found() -> None:
    never = RewriteRequest(
        tested="never",
        place="targets.rewrites.never:3:11",
        condition=Side("x > 0", True),
        earlier=(Side("x < 0", True),),
        function="never",
        code="def never(x):\n    if x < 0:\n        if x > 0:\n            return 1\n    return 0",
        args=(("x", "-1"),),
        answer="unsat",
    )
    could_not_answer = "The solver could not answer for the condition below."

    opening = request_text(never).split("Write an expression", 1)[0]

    assert "no input on the path to the condition below takes its wanted side" in opening
    assert "could not answer" not in opening
    for answer in ("timeout", "unknown"):
        asked = request_text(dataclasses.replace(never, answer=answer))
        assert could_not_answer in asked.split("Write an expression", 1)[0]
