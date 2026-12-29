"""The condition tool, which ``--llm summaries`` switches on: the request text a condition rewrite
ask sends, and its reply handed back as it came.

It implements ``pyct.rewrite.provider.RewriteProvider`` on top of ``Connection.ask``. The place
is the condition's site, ``module:line:col``, so the connection numbers each place's tries across
the run; the request text names the condition by its place too, never by its file's path.
"""

from __future__ import annotations

import re

from pyct.config.llm import SUMMARIES_TOOL
from pyct.llm.connection import Connection
from pyct.llm.tool import Tool
from pyct.results.causes import Reason
from pyct.results.llm_asks import Unanswered
from pyct.results.record import MissWhy
from pyct.rewrite.condition import FORM, IMPOSSIBLE_FORM, offers_impossible
from pyct.rewrite.number import NUMBER_FORM
from pyct.rewrite.provider import EarlierTry, RewriteReply, RewriteRequest, Side

SUMMARIES = Tool(SUMMARIES_TOOL, 6000)

# how the code reads a plain dict's key that seed JSON writes escaped (``pyct.binding.seed_keys``)
ESCAPED_KEY = (
    'A dict key shown as "!__class__" is the key "__class__" the code reads, so a condition'
    ' writes it d["__class__"], and a key shown with more "!" before "__class__" holds one "!"'
    " fewer."
)
# a quoted key of one or more "!" then "__class__", as JSON or Python writes it
_ESCAPED = re.compile(r"[\"']!+__class__[\"']")
# what a request says of the parameters of the function whose code it shows, which pyct's own call
# may run, as a class's constructor, inherited or not, or a function of the target's may call
WHOSE_PARAMETERS = (
    "Its parameters hold the input's values only when pyct's own call with the input runs it"
    " directly. When another function calls it, or it calls itself, they hold what that call"
    " passes, which can be None or of another type, even under the same name:"
)
# what a request says an answer reads and sets. It says nothing of those it may not read, which
# hold an object inside a list, tuple or dict
ONLY_THE_INPUT = (
    "An answer can read and set only parameters in the input above. Any other parameter of the"
    " tested function is left out of the call, and keeps any default it has."
)
# what a request says, below its input, an answer can change of a value's type
TYPE_CHANGES = (
    "Each parameter in the input above keeps its value's type, unless you build it from a new"
    " number, which gives an int, float, str or bool. No answer turns one of these parameters into"
    " None. A value the code computes, such as one a function passes to another or to itself, can"
    " still be None or of another type."
)
# what a request says of a condition that recorded no fork, in place of the solver's answer
NOT_FOLLOWED = (
    "pyct does not follow the value the condition below reads, so it recorded no branch there"
    " for the solver to flip."
)
# what a request says of a condition the solver answered unsat for
UNSAT_FOUND = (
    "The solver found that no input on the path to the condition below takes its wanted side."
)
# what a request asks once the solver answered unsat for the condition on the input's path, or
# the condition recorded no fork
OTHER_PATH = (
    "The input's path cannot reach the wanted side as it stands. Write an expression whose"
    " inputs reach it along another path, one you read from the code."
)
TIGHT = (
    "Write an expression on the tested function's parameters, or a new number with the parameters"
    " built from it, that is equivalent to the condition or narrower, never wider than the"
    " condition, so that every input it holds for reaches the condition and takes the wanted side."
    " Leave a value free only where every value it allows meets the condition, such as `n > 10`"
    " for the condition `n > 5`, and never `n > 3`. Within that limit, the answer should allow"
    " many inputs, not one."
)
# a condition on a new number the solver answers quickly on, and the string built from it
NUMBER_EXAMPLE = "`n > 10**30` with `s = str(n)`"
# what a request says once the solver answered timeout or unknown on an earlier try
TOO_SLOW = (
    "The solver was too slow on an earlier answer of yours, so write a tighter condition it can"
    f" answer, such as {NUMBER_EXAMPLE}."
)
# what a request says once an earlier try took the wanted side but holds for one input only
ONE_INPUT_ALLOWED = (
    "Your last answer works, but it allows one input only. Write a different one that allows many"
    " inputs, all of them taking the wanted side."
)
# what a request says of the operations the solver handles
SOLVER_HANDLES = (
    "The solver answers quickly on a string's length, an index read and a test of one"
    " character, such as `len(s)`, `s[0]`, `isdigit()` and `int(s[0])`. It often cannot answer on"
    " a search or a conversion of a whole string, such as `count`, `lstrip`, `int()` or"
    " `float()`. Prefer the first kind. For `int()` or `float()` of a whole string, write a new"
    f" number with the string built from it, such as {NUMBER_EXAMPLE}, or a narrower"
    " expression of the first kind."
)


class LlmRewrites:
    """Asks the connection for a rewrite; ``pyct.rewrite.condition`` reads the reply."""

    def __init__(self, connection: Connection) -> None:
        self.connection = connection

    def rewrite(self, request: RewriteRequest) -> RewriteReply | Unanswered:
        answer = self.connection.ask(SUMMARIES, request.place, request_text(request))
        if isinstance(answer, Unanswered):
            return answer
        return RewriteReply(answer.text, answer.cost)


def request_text(request: RewriteRequest) -> str:
    """The exact text a rewrites ask sends."""
    no_fork = request.answer == Reason.NO_FORK
    opening = _opening(request.answer, no_fork)
    parts = [
        f"pyct tests the Python function `{request.tested}` by running it on inputs a solver finds"
        f" by flipping the branches each input took. {opening} {TIGHT}"
        " pyct solves your expression, or the condition on your number, alone, with none of the"
        " path's earlier conditions, then runs its input on the real code, and keeps it only when"
        " the input takes the wanted side.",
        *_said_of_earlier(request.tries),
        SOLVER_HANDLES,
        f"Condition at {request.place}: {request.condition.text}\n"
        f"Wanted side: {_side(request.condition)}",
    ]
    parts.extend(_earlier(request, no_fork))
    parts.append(f"{_heading(request.function)}\n```python\n{request.code}\n```")
    parts.append(_input(request, no_fork))
    if request.holders:
        parts.append(
            "Parameters your condition may not read, since each holds an object inside a list,"
            " tuple or dict: " + ", ".join(request.holders)
        )
    parts.append(f"{ONLY_THE_INPUT} {TYPE_CHANGES}")
    parts.extend(_answer(request.answer, no_fork))
    if request.tries:
        tried = "\n".join(f"{each.rewrite}  ->  {each.reason}" for each in request.tries)
        parts.append(
            f"Your earlier rewrites at this condition, and what was wrong with each:\n{tried}"
        )
    parts.extend(_forms(request))
    return "\n\n".join(parts)


def _heading(function: str | None) -> str:
    """What a request says above the code it shows: the name of the function that holds the
    condition and what its parameters hold, or, with no function to name, that it is the code
    around the condition."""
    if function is None:
        return "The code around the condition:"
    return f"The code of `{function}`, which holds the condition. {WHOSE_PARAMETERS}"


def _opening(answer: str, no_fork: bool) -> str:
    """The sentence a request opens with, by what the solver answered."""
    if no_fork:
        return NOT_FOLLOWED
    if answer == MissWhy.UNSAT:
        return UNSAT_FOUND
    return "The solver could not answer for the condition below."


def _said_of_earlier(tries: tuple[EarlierTry, ...]) -> tuple[str, ...]:
    """That the solver was too slow on an earlier try, and that the last one holds for one input
    only, each when it is so."""
    slow = (TOO_SLOW,) if any(each.solver_gave_up for each in tries) else ()
    return (*slow, ONE_INPUT_ALLOWED) if tries and tries[-1].fixed else slow


def _earlier(request: RewriteRequest, no_fork: bool) -> tuple[str, ...]:
    """The earlier conditions of the path, none when it took none."""
    if not request.earlier:
        return ()
    listed = "\n".join(f"{each.text}: {_side(each)}" for each in request.earlier)
    took = "that input's path took" if no_fork else "the path took before it"
    return (f"The conditions {took}, each in its own function's names, nearest last:\n{listed}",)


def _answer(answer: str, no_fork: bool) -> tuple[str, ...]:
    """The solver's answer, none for ``no fork``, and for ``unsat`` and ``no fork`` the ask for
    another path."""
    if no_fork:
        return (OTHER_PATH,)
    said = f"The solver's answer for the condition: {answer}"
    return (said, OTHER_PATH) if answer == MissWhy.UNSAT else (said,)


def _input(request: RewriteRequest, no_fork: bool) -> str:
    """The input's values, and how the code reads a plain dict's escaped key when a value or an
    earlier try's reason shows one."""
    values = "\n".join(f"{name} = {value}" for name, value in request.args)
    shown = [value for _, value in request.args] + [each.reason for each in request.tries]
    said = f"\n{ESCAPED_KEY}" if any(_ESCAPED.search(text) for text in shown) else ""
    whose = (
        "An input that ran the condition" if no_fork else "The input whose path the solver extended"
    )
    return (
        f"{whose}, each value as JSON, or as Python writes it"
        " when JSON cannot hold it, an object as <Name object, built from ARGS>, ARGS the"
        " arguments pyct builds it from, or as <Name object>, and a value that holds an object"
        f" inside a list, tuple or dict as <holds an object>:\n{values}{said}"
    )


def _forms(request: RewriteRequest) -> tuple[str, ...]:
    """The forms a reply may take, ``impossible`` among them unless a parameter has that name."""
    offered = offers_impossible(name for name, _ in request.args)
    count, third = ("three", (IMPOSSIBLE_FORM,)) if offered else ("two", ())
    return (f"Answer with one of {count} forms, and nothing else. {FORM}", NUMBER_FORM, *third)


def _side(side: Side) -> str:
    return "true" if side.side else "false"
