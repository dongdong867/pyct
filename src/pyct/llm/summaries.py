"""The version tool, which ``--llm rewrites`` switches on: the request text a version ask sends,
and its reply's last code block.

It implements ``pyct.run.summaries.SummaryProvider`` on top of ``Connection.ask``. The place is
the function's module and qualified name, such as ``builtins.bin``, so the connection numbers
each function's tries across the run and a recording keys its reply by the name; the request text
names the function the same way, never by its file's path.
"""

from __future__ import annotations

from pyct.config.llm import REWRITES_TOOL
from pyct.llm.connection import Connection
from pyct.llm.replies import last_code_block
from pyct.llm.tool import Tool
from pyct.results.llm_asks import AskCost, Unanswered
from pyct.rewrite.condition import READS_FIELDS
from pyct.run.summary_asks import SummaryReply, SummaryRequest
from pyct.run.version_form import VERSION_CALLS

REWRITES = Tool(REWRITES_TOOL, 6000)

# why a reply with no code block gives no version
NO_CODE_BLOCK = "no code block"

# the operations pyct follows a value through, checked against core on 2026-11-14, and the changes
# it follows to a list and a dict, checked against `ConcolicList` and `ConcolicDict` on 2026-12-15
FOLLOWS = (
    "pyct follows a value through these operations, so a version built from them gives a value"
    " pyct can solve for:\n"
    "- int: compares, + - * / // %, divmod, unary -, abs, x ** n with a plain n, int, float,"
    " str, chr, min, max, sum, sorted, round, math.floor, math.ceil, math.trunc.\n"
    "- float: compares, + - * / // %, divmod, unary -, abs, int, float, round with one"
    " argument, min, max, sum, math.sqrt, math.floor, math.ceil, math.trunc, math.fabs,"
    " math.isnan, math.isinf, math.isfinite.\n"
    "- bool: compares, arithmetic, & | ^ between bools, int, float.\n"
    "- str: compares, len, +, s * k with a plain k, s[i], slices, sep.join, split, rsplit,"
    " partition, splitlines, find, rfind, index, rindex, count, startswith, endswith, upper,"
    " lower, casefold, capitalize, title, swapcase, strip, lstrip and rstrip with plain"
    " characters, zfill, center, ljust, rjust, replace, removeprefix, removesuffix, isdigit,"
    " isdecimal, isnumeric, isalpha, isalnum, isspace, isupper, islower, isascii, isprintable,"
    " int, float, ord.\n"
    "- list: len, L[i], slices, +, L * k, sum, min, max, sorted.\n"
    "- dict: len, d[k], d.get(k).\n"
    "- list changes: L[i] = v, del L[i], L.append(v), L.extend(vs), L.insert(i, v), L.pop(),"
    " L.pop(i), L.remove(v), L.clear(), L.reverse(), L.sort(), L += vs.\n"
    "- dict changes: d[k] = v, del d[k], d.pop(k), d.popitem(), d.setdefault(k, v), d.update(e),"
    " d.clear().\n"
    "An if statement, and, or and not choose between values rather than compute one. pyct does"
    " not follow bit operations on ints, ~, ** on a float or with a value pyct follows as the"
    " exponent, bin, hex, oct, bit_length, encode, decode, bytes, repr, hash, format, f-strings"
    " with text around the value, the re module, or sets."
)


# the functions a version may call by name, less the built-in exception classes it may raise
_CALLS = ", ".join(sorted(name for name in VERSION_CALLS if name.islower()))
_NOT_METHODS = " and ".join(sorted(READS_FIELDS))


class LlmSummaries:
    """Asks the connection for a called function's version and reads the reply's last code
    block."""

    def __init__(self, connection: Connection) -> None:
        self.connection = connection

    def summarize(self, request: SummaryRequest) -> SummaryReply | Unanswered:
        answer = self.connection.ask(REWRITES, request.place, request_text(request))
        if isinstance(answer, Unanswered):
            return answer
        return summary_reply(answer.text, answer.cost)


def summary_reply(text: str, cost: AskCost) -> SummaryReply:
    """The reply as the tool reads it: its last code block, or why it gives none."""
    code = last_code_block(text)
    if code is None:
        return SummaryReply("", cost, ignored=NO_CODE_BLOCK)
    return SummaryReply(code, cost)


def request_text(request: SummaryRequest) -> str:
    """The exact text a summaries ask sends: the task, the function's source or name, its recorded
    calls, the operations pyct follows, and the version's form."""
    function = request.function
    if request.source is None:
        shown = f"Its source is not shown: pyct has no file of {function} to read."
    else:
        shown = f"The source of {function}:\n```python\n{request.source}\n```"
    calls = (
        "Recorded calls of it, each with its arguments, a method's receiver first, then its"
        " answer:\n" + "\n".join(request.calls)
    )
    return "\n\n".join([_task(request), shown, calls, FOLLOWS, _form(request)])


def _task(request: SummaryRequest) -> str:
    """What the ask asks for, and what pyct checks the version on: the calls it does not show
    too, when it holds some back."""
    task = (
        "pyct tests one Python function by running it on inputs a solver finds by flipping the"
        " branches each input took. pyct does not follow the answer of the function below, so a"
        " condition that reads its answer gets no branch. Write a Python version of"
        f" {request.function}: a function that gives the answer the real one gives on the same"
        " arguments, built from operations pyct follows."
    )
    if request.changes:
        task += (
            " The version must change the lists and dicts it is given in place, as the real one"
            " does."
        )
    if not request.not_shown:
        checks = (
            "pyct checks the version on the function's recorded calls, then that it can follow"
            " the answer the version gives."
        )
    else:
        checks = (
            "pyct checks the version on the function's recorded calls, the ones shown below and"
            " ones this request does not show, so a version that only writes down the calls"
            " shown can fail. Then it checks that it can follow the answer the version gives."
        )
    return f"{task} {checks}"


def _form(request: SummaryRequest) -> str:
    """How the reply writes a version of the function, and, for a call that changed a list or
    dict, the changes its body may make."""
    function = request.function
    changes = (
        " It may also change the lists and dicts it is given: assign to an item, x[i] = v, delete"
        " one, del x[i], and call a method as a statement, xs.append(v)."
        if request.changes
        else ""
    )
    return (
        "Answer with one fenced Python code block that defines one function and nothing else: a"
        f" version of {function} of any name, which takes the function's parameters in its"
        " order, a method's receiver first as self, each parameter a bare name with a literal"
        " default when the function has one, and returns the function's answer. A parameter the"
        " real function lets a call pass by keyword keeps the real function's name, since a"
        " recorded call, or a later one, may pass it that way. Its body may"
        " assign to names and use if, for, while, break, continue, pass, return, and raise of a"
        " built-in exception class. It may read its parameters, the names it assigns, and their"
        ' items, written x[i] or d["k"]; literals; comparisons; and, or, not; arithmetic;'
        f" {_CALLS}; math.<function>; the methods of the values whose names do not start with _,"
        f" other than {_NOT_METHODS}; and itself.{changes} It has no import, other function,"
        " class, lambda, try, with, decorator or annotation."
    )
